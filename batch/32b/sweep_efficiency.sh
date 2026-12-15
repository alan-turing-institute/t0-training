#!/bin/bash
#SBATCH --job-name=train_clean_32b_sweep
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=logs/sweep/%x-%j.out
#SBATCH --error=logs/sweep/%x-%j.err

# Efficiency sweep for 32B pretraining with olmo-core (16 x 4 GH200 = 64 GPUs).
# Varies dp_config.shard_degree, ac_config.activation_memory_budget, and
# dp_config.prefetch_factor via CLI overrides on top of configs/olmo3-32B.yaml,
# to find the fastest config that still fits in memory, before committing to
# a full multi-day run. Always enables the torch.profiler callback (cheap --
# only traces a handful of steps) so every sweep run also produces a trace
# for diagnosing where step time actually goes.
#
# Usage (set before calling batch/submit.sh):
#   SHARD_DEGREE=64 AC_BUDGET=0.5 PREFETCH_FACTOR=1 RUN=sweep-sd64-b0.5-pf1 ./batch/submit.sh sweep-sd64-b0.5-pf1 batch/32b/sweep_efficiency.sh
#
# Baseline (already measured, no need to rerun): shard_degree=32, budget=0.5,
# prefetch_factor=0 -> ~74s/step, 75GB/95GB reserved.

RUN=${RUN:-sweep}
SHARD_DEGREE=${SHARD_DEGREE:-32}
AC_BUDGET=${AC_BUDGET:-0.5}
PREFETCH_FACTOR=${PREFETCH_FACTOR:-0}

module load cuda/12.6
module load gcc-native/12.3
module load brics/nccl/2.26.6-1
module load brics/aws-ofi-nccl

source .env
export WANDB_API_KEY

# Slingshot / NCCL settings for cross-node communication via libfabric/CXI
export FI_PROVIDER=cxi
export FI_CXI_DISABLE_CQ_HUGETLB=1
export FI_CXI_RX_MATCH_MODE="hybrid"
export NCCL_NET_FORCE_FLUSH="0"
export NCCL_CROSS_NIC="1"
export NCCL_DEBUG=INFO
export NCCL_DEBUG_FILE=logs/${RUN}/nccl-%h.%p.log

# Tell olmo-core the checkpoint directory is on a shared filesystem (Lustre)
export OLMO_SHARED_FS=1

# Reduce CUDA allocator fragmentation to help with OOM errors
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

MASTER_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_ADDR=$(srun --nodes=1 --ntasks=1 -w $MASTER_HOST hostname -i | tr -d ' ')
echo "MASTER_HOST: $MASTER_HOST"
echo "MASTER_ADDR from hostname -i: $MASTER_ADDR"
# Fall back to hsn0 suffix if hostname -i didn't return an IP
if [[ ! "$MASTER_ADDR" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    MASTER_ADDR="${MASTER_HOST}-hsn0"
    echo "MASTER_ADDR falling back to: $MASTER_ADDR"
fi
MASTER_PORT=29500

# check no leftover/stale processes
srun --nodes=$SLURM_NNODES --ntasks-per-node=1 nvidia-smi --query-compute-apps=pid,used_memory --format=csv

# torch.compile's Triton JIT cache defaults to ~/.triton/cache, which sits on the
# shared Lustre filesystem. Concurrent ranks compiling the same kernel there can race
# on the same cache entry and hit "stale file handle" errors. Use node-local scratch
# instead so each node's cache is isolated from Lustre and from other nodes.
export TRITON_CACHE_DIR="${LOCALDIR}/triton_cache_${SLURM_JOB_ID}"

echo "Sweep config: shard_degree=$SHARD_DEGREE activation_memory_budget=$AC_BUDGET prefetch_factor=$PREFETCH_FACTOR"

srun bash -c "mkdir -p \$TRITON_CACHE_DIR && uv run --no-sync torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=4 \
    --node_rank=\$SLURM_PROCID \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    -m t0_training.olmo configs/olmo3-32B.yaml \
    --run-name olmo3-32B-sweep-sd${SHARD_DEGREE}-b${AC_BUDGET}-pf${PREFETCH_FACTOR} \
    save_folder=checkpoints/32b/sweep/sd${SHARD_DEGREE}_b${AC_BUDGET}_pf${PREFETCH_FACTOR} \
    train_module.dp_config.shard_degree=$SHARD_DEGREE \
    train_module.ac_config.activation_memory_budget=$AC_BUDGET \
    train_module.dp_config.prefetch_factor=$PREFETCH_FACTOR \
    callbacks.profiler.enabled=true"
