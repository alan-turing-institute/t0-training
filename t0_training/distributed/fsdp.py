import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.fsdp import fully_shard

from t0_training.model.block import TransformerBlock
from t0_training.model.transformer import Transformer

# https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/distributed/fsdp.py


def compile_model(model: Transformer, dynamic: bool | None = None) -> Transformer:
    """Apply torch.compile() to each TransformerBlock individually (matches
    olmo-core's compile_model=True / apply_compile(), which compiles per-block
    since the repeated structure across layers compiles once and reuses the
    compiled graph, and per olmo-core's own warning must run before FSDP
    wrapping, not after — otherwise it would trace through DTensor
    all-gather/reshard ops instead of just the block's own computation).

    Fuses elementwise chains (RMSNorm, SwiGLU, QK-norm, rotary) that eager
    mode would otherwise execute as separate kernels, each materialising a
    full-size intermediate tensor that autograd keeps alive until backward.

    `dynamic` is passed to torch.compile. The default (None) keeps pretraining's
    behaviour; DPO passes True, since every micro-batch has a different padded
    length and the blocks would otherwise recompile for new lengths.
    """
    for i, block in enumerate(model.blocks):
        model.blocks[i] = torch.compile(block, dynamic=dynamic)
    return model


def apply_activation_checkpointing(model: Transformer) -> Transformer:
    """Wrap every TransformerBlock with PyTorch's checkpoint_wrapper (non-reentrant),
    so only each block's input is kept for backward and the block is recomputed
    there. Matches OLMo-core's full activation checkpointing.

    Order: load initial weights -> this -> compile_model -> wrap_model_fsdp
    (as OLMo-core's train module). The wrapper strips its
    `_checkpoint_wrapped_module.` prefix from state_dict() keys, so checkpoints
    are unaffected.
    """
    if any("_orig_mod" in key for key in model.state_dict()):
        raise ValueError("apply_activation_checkpointing must be called before compile_model().")
    for i, block in enumerate(model.blocks):
        model.blocks[i] = checkpoint_wrapper(block)
    return model


def wrap_model_fsdp(model: Transformer) -> Transformer:
    """Wrap a Transformer with FSDP2 (fully_shard).

    Shards parameters, gradients, and optimizer state uniformly across all ranks.
    Each TransformerBlock is sharded individually first to keep per-block peak
    memory low (params are gathered/scattered one block at a time).

    The model must be in fp32 on entry. MixedPrecisionPolicy keeps the sharded
    params in fp32 (the optimizer "master" copy) and casts to bf16 only for the
    forward/backward compute. Pre-casting the model to bf16 before wrapping would
    leave no fp32 master, so the optimizer would update bf16 weights directly —
    defeating mixed precision. Do NOT call .to(torch.bfloat16) before this.

    Args:
        model: Unwrapped fp32 Transformer, already on the correct CUDA device.

    Returns:
        The same model instance, now wrapped with FSDP2.
    """
    param_dtypes = {p.dtype for p in model.parameters()}
    if param_dtypes != {torch.float32}:
        raise ValueError(
            f"wrap_model_fsdp expects an fp32 model so MixedPrecisionPolicy can keep "
            f"an fp32 optimizer master; got param dtypes {param_dtypes}. Remove any "
            f".to(torch.bfloat16) before wrapping — the policy handles the bf16 cast."
        )

    world_size = dist.get_world_size() # total no. of GPUs across all nodes
    mesh = init_device_mesh("cuda", (world_size,))

    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, # shard params in fp32, cast to bf16 for forward/backward
        reduce_dtype=torch.float32, # reduce grads in fp32 to avoid overflow
    )

    # Shard each block individually — prevents FSDP from concatenating all
    # block params into one giant flat tensor.
    for block in model.blocks:
        fully_shard(block, mesh=mesh, mp_policy=mp_policy)

    # Shard the full model (embedding, norm, lm_head + already-sharded blocks).
    fully_shard(model, mesh=mesh, mp_policy=mp_policy)

    return model
