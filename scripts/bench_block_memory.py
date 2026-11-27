"""Compares peak GPU memory between our implementation and olmo-core's for
the same 7B model/microbatch, under real FSDP sharding on 4 GPUs.

A prior single-GPU, no-FSDP version of this script (n_layers=1, no sharding)
found our per-block compute/compile cost matches olmo-core's almost exactly
-- that ruled out per-block implementation inefficiency as the cause of the
OOM. The next lead is sharding *granularity*: olmo-core's apply_fsdp shards
the embedding and lm_head as their own separate FSDP units (and marks the
embedding as never needing to be re-gathered for backward, and the lm_head
as staying gathered through backward since it's needed again immediately),
while our wrap_model_fsdp bundles embedding+norm+lm_head into one
undifferentiated root unit alongside each individually-sharded block. That
only matters once FSDP is actually sharding across >1 rank, which is why
the earlier single-GPU test couldn't see it -- hence testing it here with
real n_layers=32 on 4 ranks.

Loss is plain cross-entropy (no z-loss, no return_logits=False fusion) for
both arms, to keep the lm_head/loss handling identical and out of this
comparison -- this is about FSDP wrapping, not loss computation.

Run on a single node with 4 GPUs, from the repo root:
    uv run --no-sync torchrun --nproc_per_node=4 scripts/bench_block_memory.py
"""

import os

# Triton's JIT cache defaults to ~/.triton/cache on shared Lustre; 4 ranks
# compiling the same kernels concurrently can race on it (see train_clean.sh).
# Must be set before torch/triton is imported.
_cache_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("TORCHELASTIC_RUN_ID") or "bench"
os.environ.setdefault("TRITON_CACHE_DIR", f"{os.environ.get('LOCALDIR', '/tmp')}/triton_cache_{_cache_id}")

import torch
import torch.distributed as dist
import torch.nn.functional as F
from olmo_core.data import TokenizerConfig

VOCAB_SIZE = TokenizerConfig.dolma2().padded_vocab_size()
D_MODEL = 4096
N_HEADS = 32
N_KV_HEADS = 32
FFN_HIDDEN_DIM = 11008
SEQ_LEN = 2048
MICROBATCH_TOKENS = 8192
BATCH = MICROBATCH_TOKENS // SEQ_LEN
DISTRIBUTED = "LOCAL_RANK" in os.environ
N_LAYERS = 32 if DISTRIBUTED else 1  # full 7B depth once we're sharding across ranks


def build_ours():
    from t0_training.distributed import compile_model, wrap_model_fsdp
    from t0_training.model.config import TransformerConfig
    from t0_training.model.transformer import Transformer

    cfg = TransformerConfig(
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_kv_heads=N_KV_HEADS,
        n_layers=N_LAYERS,
        ffn_hidden_dim=FFN_HIDDEN_DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=SEQ_LEN,
        sliding_window_pattern=(4096, 4096, 4096, -1),
        force_full_attention_on_first_layer=False,
        force_full_attention_on_last_layer=True,
    )
    model = Transformer(cfg).cuda()  # stays fp32 on entry -- see wrap_model_fsdp's docstring
    model = compile_model(model)
    if DISTRIBUTED:
        return wrap_model_fsdp(model)
    # flash_attn requires fp16/bf16 inputs.
    # We do this directly since `autocast` doesn't suffice
    return model.to(torch.bfloat16)


def build_olmo_core():
    from olmo_core.nn.transformer import TransformerConfig as OlmoTransformerConfig

    cfg = OlmoTransformerConfig.olmo3_7B(vocab_size=VOCAB_SIZE, n_layers=N_LAYERS)
    model = cfg.build(init_device="cuda")
    model.apply_compile()
    if DISTRIBUTED:
        model.apply_fsdp(param_dtype=torch.bfloat16)
        return model
    return model.to(torch.bfloat16)


def run_step(model, input_ids, labels):
    logits = model(input_ids)
    loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE).float(), labels.view(-1))
    loss.backward()
    model.zero_grad(set_to_none=True)


def bench(name, build_fn, rank):
    torch.manual_seed(0)
    model = build_fn()
    input_ids = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN), device="cuda")
    labels = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN), device="cuda")

    torch.cuda.reset_peak_memory_stats()
    run_step(model, input_ids, labels)  # triggers compilation
    torch.cuda.synchronize()
    cold_peak = torch.cuda.max_memory_allocated() / 1e9

    torch.cuda.reset_peak_memory_stats()
    run_step(model, input_ids, labels)  # already compiled
    torch.cuda.synchronize()
    warm_peak = torch.cuda.max_memory_allocated() / 1e9

    if DISTRIBUTED:
        # FSDP sharding can make peak memory uneven across ranks (e.g. rank 0
        # often drives logging/extra bookkeeping), so report every rank's.
        world_size = dist.get_world_size()
        cold_all = [None] * world_size
        warm_all = [None] * world_size
        dist.all_gather_object(cold_all, cold_peak)
        dist.all_gather_object(warm_all, warm_peak)
        if rank == 0:
            cold_str = ", ".join(f"{v:.2f}" for v in cold_all)
            warm_str = ", ".join(f"{v:.2f}" for v in warm_all)
            print(f"{name:12s}  cold(compiling) per-rank=[{cold_str}] GB")
            print(f"{'':12s}  warm(compiled)  per-rank=[{warm_str}] GB")
    else:
        print(f"{name:12s}  cold(compiling)={cold_peak:6.2f} GB   warm(compiled)={warm_peak:6.2f} GB")

    del model, input_ids, labels
    torch.cuda.empty_cache()


def main():
    rank = 0
    if DISTRIBUTED:
        from t0_training.distributed import init_distributed

        _, rank, _ = init_distributed()

    if rank == 0:
        print(
            f"microbatch_tokens={MICROBATCH_TOKENS}  (batch={BATCH}, seq_len={SEQ_LEN})  "
            f"vocab_size={VOCAB_SIZE}  n_layers={N_LAYERS}  distributed={DISTRIBUTED}"
        )

    bench("ours", build_ours, rank)
    if DISTRIBUTED:
        dist.barrier()
    bench("olmo-core", build_olmo_core, rank)


if __name__ == "__main__":
    main()
