"""DPO training loop, following open-instruct's DPO as used for OLMo 3 7B Think.

The pretraining `Trainer` stays untouched; this shares its CheckpointManager
and scheduler module. Per micro-step:

    logits = policy(input_ids)                              # [2B, T, V]: B chosen, then B rejected
    logp_sum, n_tokens = sequence_logps(logits, labels)     # [2B], [2B]
    ref = reference_cache.lookup(index)                     # [B] each, computed once at step 0
    loss = dpo_loss(policy[:B], policy[B:], ref_chosen, ref_rejected)
    (loss / grad_accum_steps).backward()

Each optimizer step sees global_batch_pairs pairs, every pair weighted equally:
each micro-batch's loss is a mean over its pairs, divided by the accumulation
steps, and FSDP averages the gradients across ranks.
"""

import time
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.distributed as dist
from olmo_core.optim import SkipStepOptimizer
from torch.distributed.tensor import DTensor
from torch.nn.utils import clip_grad_norm_

from t0_training.data.preference_dataset import PreferenceDataLoader
from t0_training.model.config import TransformerConfig
from t0_training.optim import build_optimizer
from t0_training.train.checkpoint import CheckpointManager, capture_rng_state, restore_rng_state
from t0_training.train.dpo_loss import LossType, dpo_loss, reward_metrics, dpo_logp, sequence_logps
from t0_training.train.reference_cache import ReferenceCache
from t0_training.train.scheduler import get_linear_lr, get_lr, set_lr


@dataclass
class DPOTrainingConfig:
    # Loss (Phase 6)
    loss_type: LossType = "dpo_norm"
    beta: float = 5.0

    # Optimizer. "adamw": torch.optim.AdamW (fused, PyTorch's default eps).
    # "skip_step_adamw": the repo's SkipStepAdamW (build_optimizer), which also
    # skips outlier steps. Both use betas and weight_decay from here.
    optimizer: Literal["adamw", "skip_step_adamw"] = "adamw"
    betas: tuple[float, float] = (0.9, 0.999)
    max_lr: float = 8e-8
    weight_decay: float = 0.0
    # Max gradient norm; None turns clipping off (the norm is still logged).
    grad_clip: float | None = 1.0

    # LR schedule: linear warmup over int(warmup_ratio * max_steps) steps, then
    # linear decay to 0 ("linear") or cosine decay to min_lr ("cosine").
    lr_schedule: Literal["linear", "cosine"] = "linear"
    warmup_ratio: float = 0.1
    min_lr: float = 0.0  # cosine only

    # Batch: grad_accum_steps = global_batch_pairs / (world_size * microbatch_pairs)
    global_batch_pairs: int = 128
    microbatch_pairs: int = 1
    # None = one epoch: n_pairs // global_batch_pairs (only full batches become steps).
    max_steps: int | None = None
    # FSDP gradient sync during accumulation, as the pretraining TrainingConfig.
    # True: reduce-scatter after every micro-batch, so gradients stay sharded
    # (fp32: 4 B x params / world_size per GPU). False: sync only on the last
    # micro-batch; FSDP keeps FULL unsharded fp32 gradients (~27 GiB for 7B)
    # on every GPU between micro-batches.
    grad_sync_every_microbatch: bool = True

    # Model setup, applied by scripts/train_dpo.py before FSDP wrapping.
    activation_checkpointing: bool = True

    # Data order (PreferenceDataLoader's DistributedSampler seed)
    seed: int = 42

    # Checkpointing
    save_dir: str | None = None
    save_interval: int = 100
    keep_last_n_checkpoints: int = 3

    # Logging
    log_interval: int = 1
    wandb_project: str | None = None
    run_name: str | None = None
    peak_flops_per_gpu: float = 989e12


def build_dpo_optimizer(model: torch.nn.Module, cfg: DPOTrainingConfig) -> torch.optim.Optimizer:
    """The optimizer selected by cfg.optimizer. Both options decay only 2D+
    parameters (weight matrices), as build_optimizer does; with the default
    weight_decay=0.0 this makes no difference."""
    if cfg.optimizer == "skip_step_adamw":
        return build_optimizer(model, lr=cfg.max_lr, weight_decay=cfg.weight_decay, betas=cfg.betas)
    if cfg.optimizer == "adamw":
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(
            [
                {"params": [p for p in params if p.ndim >= 2], "weight_decay": cfg.weight_decay},
                {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
            ],
            lr=cfg.max_lr,
            betas=cfg.betas,
            fused=True,
        )
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")


def attention_flops(model_config: TransformerConfig, seq_len: int) -> float:
    """Training FLOPs (forward + backward) of the attention score and value
    matmuls for one sequence of `seq_len` tokens, which 6 x params leaves out.

    Per layer, a query at position i attends to min(i + 1, window) keys; QK^T
    and AV each cost 2 * d_model FLOPs per (query, key), and backward costs
    twice forward: 3 * 2 * 2 * d_model = 12 * d_model per (query, key).
    """
    total = 0
    for layer in range(model_config.n_layers):
        window = model_config.window_size_for_layer(layer)
        if window is None or window >= seq_len:
            keys = seq_len * (seq_len + 1) // 2
        else:  # positions 0..window-1 see i+1 keys, the rest see window keys
            keys = window * (window + 1) // 2 + (seq_len - window) * window
        total += keys
    return 12.0 * model_config.d_model * total


class DPOTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        loader: PreferenceDataLoader,
        reference_cache: ReferenceCache,
        config: DPOTrainingConfig,
        world_size: int,
        rank: int,
        model_config: TransformerConfig | None = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.loader = loader
        self.reference_cache = reference_cache
        self.config = config
        self.world_size = world_size
        self.rank = rank
        self.model_config = model_config if model_config is not None else model.config
        self.device = torch.device(f"cuda:{torch.cuda.current_device()}")

        # The optimizer must hold the model's master parameters - call reshard() to discard any gathered params.
        if hasattr(model, "reshard"):
            model.reshard()
        # check that the optimizer's parameters are exactly the model's parameters
        model_params = {id(p) for p in model.parameters()}
        optim_params = {id(p) for group in optimizer.param_groups for p in group["params"]}
        if optim_params != model_params:
            raise ValueError(
                "the optimizer's parameters are not the model's parameters; build the optimizer "
                "after the model is resharded (e.g. after the reference-cache pass)"
            )

        dataset = loader.dataset
        self.real_vocab = dataset.real_vocab
        self.pad_token_id = dataset.pad_token_id
        if len(reference_cache) != len(dataset):
            raise ValueError(f"reference cache has {len(reference_cache)} pairs, dataset has {len(dataset)}")
        if loader.batch_size != config.microbatch_pairs:
            raise ValueError(
                f"loader.batch_size ({loader.batch_size}) must equal microbatch_pairs ({config.microbatch_pairs})"
            )

        pairs_per_microstep = world_size * config.microbatch_pairs
        if config.global_batch_pairs % pairs_per_microstep != 0:
            raise ValueError(
                f"global_batch_pairs ({config.global_batch_pairs}) must be divisible by "
                f"world_size x microbatch_pairs ({world_size} x {config.microbatch_pairs})"
            )
        self.grad_accum_steps = config.global_batch_pairs // pairs_per_microstep

        self.max_steps = (
            config.max_steps if config.max_steps is not None else len(dataset) // config.global_batch_pairs
        )
        if self.max_steps < 1:
            raise ValueError(f"max_steps is {self.max_steps}: fewer pairs than one global batch?")
        self.warmup_steps = int(config.warmup_ratio * self.max_steps)

        # DTensor.numel() is the global size, so this is the full model's count under FSDP.
        self.n_params = sum(p.numel() for p in model.parameters())

        self.global_step = 0
        self.global_pairs_seen = 0
        self.global_tokens_seen = 0
        self.history: list[dict[str, float]] = []  # per-step metrics, on every rank

        self.checkpoint_manager = (
            CheckpointManager(config.save_dir, keep_last_n=config.keep_last_n_checkpoints)
            if config.save_dir is not None
            else None
        )
        self._wandb_init()

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "global_step": self.global_step,
            "global_pairs_seen": self.global_pairs_seen,
            "global_tokens_seen": self.global_tokens_seen,
            "max_steps": self.max_steps,
            "data_loader": self.loader.state_dict(),
            "world_size": self.world_size,
            "rng": capture_rng_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["max_steps"] != self.max_steps:
            raise ValueError(
                f"checkpoint was written with max_steps={state['max_steps']}, this run has "
                f"{self.max_steps}; the LR schedule would change"
            )
        self.loader.load_state_dict(state["data_loader"])
        self.global_step = state["global_step"]
        self.global_pairs_seen = state["global_pairs_seen"]
        self.global_tokens_seen = state["global_tokens_seen"]
        restore_rng_state(state["rng"])

    def resume_from_latest(self) -> int:
        """Loads the most recent checkpoint under save_dir, if any (policy,
        optimizer, step, data position, RNG). Returns the step to resume from
        (0 if there is none)."""
        if self.checkpoint_manager is None:
            return 0
        ckpt_dir = self.checkpoint_manager.latest_checkpoint()
        if ckpt_dir is None:
            return 0
        state = self.checkpoint_manager.load(ckpt_dir, self.model, self.optimizer)
        self.load_state_dict(state)
        return self.global_step

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _wandb_init(self) -> None:
        self._use_wandb = False
        if self.config.wandb_project and self.rank == 0:
            try:
                import wandb

                wandb.init(project=self.config.wandb_project, name=self.config.run_name)
                self._use_wandb = True
            except ImportError:
                pass

    def _peak_memory_gib(self) -> tuple[float, float]:
        """Peak GPU memory on this rank since the last call, in GiB, then reset the peak
        (as the pretraining Trainer). Returns (allocated, reserved): memory held by
        tensors, and by PyTorch's caching allocator; a large gap points to fragmentation."""
        allocated = torch.cuda.max_memory_allocated(self.device) / 2**30
        reserved = torch.cuda.max_memory_reserved(self.device) / 2**30
        torch.cuda.reset_peak_memory_stats(self.device)
        return allocated, reserved

    def _log(self, step: int, metrics: dict[str, float]) -> None:
        if self.rank != 0:
            return
        print(
            f"step={step:6d}/{self.max_steps}  loss={metrics['train/loss']:.4f}  "
            f"acc={metrics['rewards/accuracy']:.3f}  margin={metrics['rewards/margin']:.4f}  "
            f"grad_norm={metrics['train/grad_norm']:.3f}  lr={metrics['train/lr']:.2e}  "
            f"tok/s={metrics['train/tokens_per_sec']:.0f}  real_tok/s={metrics['train/real_tokens_per_sec']:.0f}  "
            f"MFU={metrics['train/mfu']:.1%}  "
            f"peak_mem={metrics['train/peak_mem_allocated_gib']:.1f}/{metrics['train/peak_mem_reserved_gib']:.1f} GiB "
            f"(alloc/reserved)",
            flush=True,
        )
        if self._use_wandb:
            import wandb

            wandb.log(metrics, step=step)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _lr(self, step: int) -> float:
        cfg = self.config
        if cfg.lr_schedule == "linear":
            return get_linear_lr(step, self.warmup_steps, self.max_steps, cfg.max_lr)
        if cfg.lr_schedule == "cosine":
            return get_lr(step, self.warmup_steps, self.max_steps, cfg.max_lr, cfg.min_lr)
        raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")

    def _micro_step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """Forward + backward for one micro-batch. Returns detached values for
        the metrics: the micro-batch's mean loss, then per-pair chosen/rejected
        rewards and policy chosen/rejected log-probs ([B] each), plus computed
        and real (non-pad) token counts and the attention FLOPs."""
        cfg = self.config
        input_ids = batch["input_ids"].to(self.device, non_blocking=True)
        labels = batch["labels"].to(self.device, non_blocking=True)
        B = batch["index"].numel()

        logits = self.model(input_ids)  # [2B, T, V]
        logp_sum, n_tokens = sequence_logps(logits, labels, self.real_vocab)
        del logits # memory saving
        policy = dpo_logp(logp_sum, n_tokens, cfg.loss_type)

        ref_chosen_sum, ref_chosen_n, ref_rejected_sum, ref_rejected_n = self.reference_cache.lookup(
            batch["index"], self.device
        )
        ref_chosen = dpo_logp(ref_chosen_sum, ref_chosen_n, cfg.loss_type)
        ref_rejected = dpo_logp(ref_rejected_sum, ref_rejected_n, cfg.loss_type)

        loss, chosen_rewards, rejected_rewards = dpo_loss(
            policy[:B], policy[B:], ref_chosen, ref_rejected, cfg.beta
        )
        (loss / self.grad_accum_steps).backward()

        n_rows, T = input_ids.shape
        computed_tokens = n_rows * T
        real_tokens = int((batch["input_ids"] != self.pad_token_id).sum())  # on CPU: no GPU sync
        attn = n_rows * attention_flops(self.model_config, T)
        return (
            loss.detach(), chosen_rewards, rejected_rewards,
            policy[:B].detach(), policy[B:].detach(), computed_tokens, real_tokens, attn,
        )

    def train(self, start_step: int = 0, stop_step: int | None = None) -> None:
        """Trains from start_step to max_steps, or to stop_step if given (to
        end a run early without changing the LR schedule, which always spans
        max_steps)."""
        cfg = self.config
        end = self.max_steps if stop_step is None else min(stop_step, self.max_steps)
        self.model.train()
        self.global_step = start_step
        data_iter = iter(self.loader)
        t_last = time.perf_counter()
        window = {"computed": 0.0, "real": 0.0, "flops": 0.0}

        for step in range(start_step, end):
            self.optimizer.zero_grad(set_to_none=True) # set_to_none saves memory and is faster than zeroing

            # Per micro-batch values for the step's metrics.
            losses, chosen_rewards, rejected_rewards, chosen_logps, rejected_logps = [], [], [], [], []
            computed = real = 0
            flops = 0.0
            for micro_step in range(self.grad_accum_steps):
                batch = next(data_iter)
                # If grad_sync_every_microbatch is False, reduce-scatter only on the last micro-batch.
                if not cfg.grad_sync_every_microbatch and hasattr(self.model, "set_requires_gradient_sync"):
                    self.model.set_requires_gradient_sync(micro_step == self.grad_accum_steps - 1)
                (mb_loss, mb_chosen_rewards, mb_rejected_rewards, mb_chosen_logps, mb_rejected_logps,
                 mb_computed, mb_real, mb_attn_flops) = self._micro_step(batch)
                losses.append(mb_loss)
                chosen_rewards.append(mb_chosen_rewards)
                rejected_rewards.append(mb_rejected_rewards)
                chosen_logps.append(mb_chosen_logps)
                rejected_logps.append(mb_rejected_logps)
                computed += mb_computed
                real += mb_real
                flops += 6.0 * self.n_params * mb_computed + mb_attn_flops

            grad_norm = clip_grad_norm_(
                self.model.parameters(), cfg.grad_clip if cfg.grad_clip is not None else float("inf")
            )
            if isinstance(grad_norm, DTensor):
                grad_norm = grad_norm.full_tensor()

            # Global means over all pairs in the step (every rank has the same
            # number of pairs, so averaging rank means is exact).
            local = reward_metrics(torch.cat(chosen_rewards), torch.cat(rejected_rewards))
            local["train/loss"] = torch.stack(losses).mean()
            local["logps/chosen"] = torch.cat(chosen_logps).mean()
            local["logps/rejected"] = torch.cat(rejected_logps).mean()
            names = sorted(local)
            stacked = torch.stack([local[k].float() for k in names]) # [loss, accuracy, margin, logps/chosen, logps/rejected]
            counts = torch.tensor([computed, real, flops], dtype=torch.float64, device=self.device)
            # reduce across ranks if using distributed set up. 
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(stacked, op=dist.ReduceOp.AVG)
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)

            if isinstance(self.optimizer, SkipStepOptimizer):
                self.optimizer.latest_loss = stacked[names.index("train/loss")].clone()
                self.optimizer.latest_grad_norm = grad_norm.detach().clone()

            lr = self._lr(step)
            set_lr(self.optimizer, lr)
            self.optimizer.step()

            self.global_step = step + 1
            self.global_pairs_seen += cfg.global_batch_pairs
            computed_g, real_g, flops_g = counts.tolist()
            self.global_tokens_seen += int(computed_g)
            window["computed"] += computed_g
            window["real"] += real_g
            window["flops"] += flops_g

            metrics = dict(zip(names, stacked.tolist()))
            metrics.update({"train/grad_norm": grad_norm.item(), "train/lr": lr})
            self.history.append(metrics)

            if self.global_step % cfg.log_interval == 0 or self.global_step == self.max_steps:
                t_now = time.perf_counter()
                elapsed = t_now - t_last
                metrics.update({
                    "train/tokens_per_sec": window["computed"] / elapsed,
                    "train/real_tokens_per_sec": window["real"] / elapsed,
                    "train/padding_fraction": 1.0 - window["real"] / max(window["computed"], 1.0),
                    "train/mfu": window["flops"] / elapsed / (self.world_size * cfg.peak_flops_per_gpu),
                    "train/pairs_seen": self.global_pairs_seen,
                })
                # Peak memory on rank 0 since the last report (ranks are symmetric under FSDP).
                mem_alloc, mem_reserved = self._peak_memory_gib()
                metrics.update({
                    "train/peak_mem_allocated_gib": mem_alloc,
                    "train/peak_mem_reserved_gib": mem_reserved,
                })
                self._log(self.global_step, metrics)
                t_last = t_now
                window = {"computed": 0.0, "real": 0.0, "flops": 0.0}

            if self.checkpoint_manager is not None and (
                self.global_step % cfg.save_interval == 0 or self.global_step == self.max_steps
            ):
                self.checkpoint_manager.save(self.global_step, self.model, self.optimizer, self.state_dict())
