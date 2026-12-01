#!/bin/bash
#SBATCH --job-name=train_t0_7b
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --output=logs/run1/%x-%j.out
#SBATCH --error=logs/run1/%x-%j.err

# Train the 7B model with OUR implementation (scripts/train.py), mirroring the
# olmo-core reference run in batch/7b/train_clean.sh: same node count (4x4
# GH200), so global_batch_size 262144 / (8192 tokens/rank * 16 ranks) = 2
# grad-accum steps. Resumes from the latest checkpoint in save_dir if present.

RUN=${RUN:-run1}

# Reduces allocator fragmentation to help avoid OOM on the 7B model (#29).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True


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

# verbose NCCL logging straight to stderr
export NCCL_DEBUG=INFO

# dump NCCL flight-recorder state on a collective timeout (#29)
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE=logs/${RUN}/nccl_trace_${SLURM_JOB_ID}_rank_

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

srun bash -c "uv run --no-sync torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=4 \
    --node_rank=\$SLURM_PROCID \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    scripts/train.py --config t0_training/configs/config_7b.py --run-name $RUN"
