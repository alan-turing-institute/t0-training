# OLMo3 7B parallelism scaling experiments

30 Nov 2026

## Summary

> **Draft, needs review.** Check the numbers and conclusions before sharing or acting on them.

<details>
<summary>Show summary</summary>

Keep FSDP as the default for OLMo3 7B on 16 GH200 GPUs. float8 is the only variant that beats it: 11% more throughput (151k vs 136k tokens/s) and 7 GiB less memory per GPU. Seven of the nine variants completed 200 steps. The rest trade speed for memory that a 7B model at 2,048-token sequences does not need.

- **float8:** +11%, 7 GiB less memory, same loss at step 200. It needs a run of a few thousand steps to confirm loss parity before we adopt it.
- **HSDP:** same speed as FSDP, 21 GiB more memory. Nothing to gain at 4 nodes.
- **Full activation checkpointing (AC):** -17% throughput, memory down 70% (49 to 15 GiB). Use it only when the memory buys something.
- **PP, TP=2, CP=2:** 12-32% slower. TP and CP save about 18 GiB, and PP uses 24 GiB more. They are built for larger models or longer contexts.
- **DDP + AC:** no result after three attempts. It runs out of GPU memory, most likely because host memory spills into the GPU's HBM. Plain DDP was not run.

</details>

## Setup

Every variant trains OLMo3 7B for 200 steps with the same data and hyperparameters, and changes only parallelism or precision.

- **Hardware:** Isambard-AI, 4 nodes x 4 GH200 (95 GiB HBM each) = 16 GPUs, Slingshot 11 with the NCCL libfabric plugin (RDMA confirmed in every run).
- **Training:** sequence length 2,048, global batch 262,144 tokens (128 sequences), micro-batch 8,192 tokens per rank, `torch.compile` on, bf16 parameters with fp32 gradient reduction, AdamW at lr 1e-3, 100 warm-up steps. 200 steps = 52.4M tokens.
- **Software:** OLMo-core `704625a`, torch 2.11.0+cu126, flash-attn 2.7.4.post1, Python 3.13.
- **Running it:** `batch/7b/scaling/submit_experiments.sh` submits one job per variant, and `summarize_experiments.sh` collects the metrics from `logs/exp-<variant>/`.

| Variant | Config | Change from base |
| --- | --- | --- |
| base | `olmo3-7B.yaml` | FSDP across all 16 GPUs |
| hsdp | `olmo3-7B-hsdp.yaml` | Shard within a node (4), replicate across nodes (4) |
| float8 | `olmo3-7B-float8.yaml` | FSDP + rowwise FP8 matmuls (torchao), `lm_head.w_out` kept in bf16 |
| ac | `olmo3-7B-ac.yaml` | FSDP + full activation checkpointing |
| cp | `olmo3-7B-cp.yaml` | Context parallel 2, Ulysses all-to-all (DP = 8) |
| tp | `olmo3-7B-tp.yaml` | Tensor parallel 2 (DP = 8) |
| pp | `olmo3-7B-pp.yaml` | Pipeline parallel, 2 ranks x 2 interleaved stages, `CustomInterleaved1F1B` (DP = 8) |
| ddp | `olmo3-7B-ddp.yaml` | Plain DDP, full bf16 replica per GPU |
| ddp-ac | `olmo3-7B-ddp-ac.yaml` | DDP + full AC + non-foreach AdamW |

## Results

Seven variants completed all 200 steps. Only float8 beats FSDP. AC has by far the smallest memory footprint, and PP and HSDP the largest.

| Variant | Step time (s) | Throughput (tokens/s) | vs base | Real MFU | Active / reserved memory (GiB) | CE loss at step 200 |
| --- | --- | --- | --- | --- | --- | --- |
| **float8** | **1.74** | **151k** | **+11%** | **41%** | **41.6 / 44.8** | **5.92** |
| hsdp | 1.91 | 137k | +1% | 37% | 69.6 / 74.1 | 5.92 |
| base (FSDP) | 1.92 | 136k | baseline | 37% | 48.9 / 52.9 | 5.97 |
| pp | 2.18 | 120k | -12% | 33% | 73.1 / 77.9 | 5.95 |
| ac | 2.33 | 112k | -17% | 31% | 14.8 / 20.6 | 5.95 |
| cp | 2.75 | 95k | -30% | 26% | 30.2 / 33.5 | 5.94 |
| tp | 2.81 | 93k | -32% | 25% | 31.7 / 33.8 | 5.89 |

Source: OLMo-core speed monitor, `logs/exp-<variant>/`, jobs 8840127-8840132, 8888907, 8888908 (25-26 Nov) and 8928639 (pp, 28 Nov 2026).

- **Throughput** is the logged per-device tokens/s x 16, which matches the global batch divided by the step time. It is averaged over all 200 steps, including `torch.compile` warm-up.
- **Real MFU** is the logged TFLOPs per GPU divided by the 989 TFLOPS dense bf16 peak, for float8 too. The logged MFU (80-130%) is about 3x too high (see Infrastructure issues).
- **Loss** fell from 12.3 to 5.89-5.97 in every run. At 52M tokens the spread is noise, and TP, CP and float8 do not see data in the same order or precision as base, so loss cannot rank the variants.

## Why each variant lands where it does

At 7B with 2,048-token sequences, the only hard constraint is that the 117 GB of optimizer state must be sharded. FSDP does that cheaply, and float8 speeds up the matmuls that make up 90% of the compute. The other techniques pay in communication or memory for problems this model does not have.

| Variant | Result | Why |
| --- | --- | --- |
| FSDP | Baseline: 37% MFU, 49 GiB | The 32 equal 202M blocks are all-gathered one at a time and overlapped with compute, so communication stays hidden at this scale. |
| float8 | +11%, 7 GiB less | Over 90% of FLOPs are in seven large, FP8-friendly matrices per block. Attention, norms, the bf16 LM head, communication and scaling casts keep the gain far from 2x. |
| HSDP | +1%, 21 GiB more | All-gathers stay on NVLink, but cross-node traffic is not the bottleneck at 4 nodes. Sharding 4 ways leaves 29 GB of state per GPU instead of 7.3 GB, as predicted. It may pay off at larger node counts. |
| AC | -17%, 34 GiB less | Activations, not weights, fill memory (about 40 of 52 GB), so dropping them frees the most. Each block's forward runs twice (+31% FLOPs), but step time rises only 21% because communication does not grow. |
| PP | -12%, 24 GiB more | Each rank holds activations for several in-flight micro-batches, and 4 micro-batches per rank per step probably leave part of the pipeline bubble exposed. The embedding and the 100k-vocab head weigh down the end stages. It needs our OLMo-core patch, and evaluators do not work under PP. |
| CP=2 (Ulysses) | -30%, 19 GiB less | Attention is under 4% of FLOPs at 2,048 tokens, and the sliding window never binds, so there is little to split. Every block adds all-to-alls. Ulysses is used because ring attention needs `ring-flash-attn`, which is not installed. |
| TP=2 | -32%, 17 GiB less | Every block adds activation collectives in forward and backward, with too little compute per GPU to hide them, and halved matrices run less efficiently. |
| DDP + AC | No result | Each GPU holds a full replica: about 58 GB of bf16 weights, gradients and Adam state. See Open issues. |

## Open issues

### DDP + AC runs out of GPU memory

The last two attempts (jobs 8914236 and 8928565) failed the same way on the first forward. DDP tried to allocate 13.6 GiB for its gradient buckets, and the failing process held only 42-44 GiB, yet about 83 GiB of the GPU was in use. Setting `expandable_segments` did not help, so this is not fragmentation.

The likely cause is host memory landing in HBM. Both runs peaked at 426-435 GB of host memory per node (Slurm MaxRSS), against about 120 GB for FSDP, AC and PP, on nodes with 460 GB. On the GH200, Linux sees each GPU's HBM as a NUMA node, so once the Grace memory is full, host pages can land in HBM and CUDA counts them as used. Each time only one rank failed, on different nodes, so a bad node is unlikely.

We have not found what uses the extra ~300 GB of host memory under DDP. It is not the weights, which are built on the meta device and materialised directly on the GPU. Plain DDP (58 GB of state plus about 40 GB of activations) is expected to run out of memory anyway and is only useful as a reference.

### PP needs a patch for an OLMo-core bug

In the pinned OLMo-core (`704625ad`, still on `main`), the PP train module's `run_pipeline` adds a forward hook that replaces the last stage's `LMOutputWithLoss` with a plain loss tensor. `CustomPipelineStage` then asserts that the output is still an `LMOutputWithLoss`. The train module accepts only custom schedules, so every PP run fails. Our patch in `t0_training/olmo/olmo_core_patches.py`, applied at the start of `train()`, skips the hook when all stages are custom stages, and sums the CE and Z losses from the per-micro-batch outputs the schedule already returns. Remove it once the pin includes an upstream fix.

Evaluators are switched off automatically under PP, because OLMo-core's evaluator callbacks reject the PP train module. The downstream evaluator is also off under TP and CP, because it needs full logits.

### Infrastructure issues

- **wandb crash at shutdown (fixed).** OLMo-core calls `wandb.finish(..., quiet=True)`, and wandb 0.29 removed `quiet`. Rank 0 raised a `TypeError` after the last step, so every run was marked FAILED, and real errors in crashed runs were hidden. `pyproject.toml` now pins `wandb>=0.24.2,<0.29`. Metrics are unaffected, but `step200` checkpoints from before the fix may be incomplete.
- **Logged MFU is about 3x too high (open).** OLMo-core does not recognise the GH200 and uses the A100 peak of 312 TFLOPS. Fix it upstream in `get_device_peak_flops_per_second`, or compute MFU ourselves.
- **Stale checkpoints block reruns (process).** With `save_overwrite: false`, a run that dies after saving `step0` blocks every later run with the same name. Move failed run directories aside before resubmitting, or set `save_overwrite: true` for experiments.
- **venv sync.** Use `uv sync --python 3.13 --managed-python --extra nvidia-cu126`, as in `batch/install.sh`. A plain `uv sync` drops the CUDA builds of torch and flash-attn.

### Failed runs

| Date | Job | Variant | Failure | Fix |
| --- | --- | --- | --- | --- |
| 28 Nov | 8928565 | ddp-ac | Out of memory on the first forward, as in 8914236 | Open, see above |
| 27 Nov | 8914236 | ddp-ac | Out of memory: 13.6 GiB allocation, 13.15 GiB free, 44 GiB held by the process | `expandable_segments:True`, which did not help |
| 27 Nov | 8914235 | pp | `AssertionError: Last stage output must be LMOutputWithLoss` | OLMo-core patch. Passed as 8928639 |
| 26 Nov | 8892391, 8892392 | pp, ddp-ac | `FileExistsError` on a stale `step0` | Old checkpoint directories moved aside |
| 26 Nov | 8888997 | ddp-ac | Out of memory: 92 of 95 GiB in use | AdamW `foreach: false` |
| 26 Nov | 8888906 | pp | `1F1B` rejected: only OLMo-core's custom schedules are supported | `CustomInterleaved1F1B`, 2 stages per rank |
| 25 Nov | 8840130, 8840131, 8840133 | pp, cp, float8 | Startup failures: evaluators reject PP, ring attention needs `ring-flash-attn`, `lm_head` is not a module name | Evaluators off under PP, Ulysses attention, `modules_to_ignore: lm_head.w_out` |

## Background: the model and where its compute and memory go

### The model

OLMo3 7B is a decoder-only transformer with 7.30B parameters, 89% of them in 32 identical 202M blocks. That uniform, layer-heavy shape decides how well each technique fits.

| Component | Shape | Parameters |
| --- | --- | --- |
| Token embedding | 100,352 vocab x 4,096 | 411M |
| 32 transformer blocks | 202M each | 6.48B |
| - attention, per block | Q, K, V, O: four 4,096 x 4,096 matrices | 67M |
| - SwiGLU feed-forward, per block | w1, w3: 4,096 to 11,008; w2: 11,008 to 4,096 | 135M |
| Final norm + output head (untied) | 4,096 x 100,352 | 411M |
| **Total** | | **7.30B** |

- **Attention:** 32 query and 32 key/value heads of 128 dimensions, with no grouped-query attention, so K and V are as large as Q. It uses QK-norm, RoPE (theta 500,000) and flash-attention 2.
- **Sliding windows:** 3 of every 4 layers use a 4,096-token window. Our sequences are 2,048 tokens, so the window never binds.
- **Other:** RMSNorm on each sublayer's output (OLMo 2 ordering). The embedding and head are untied, which PP requires. dolma2 tokenizer, 100,278 tokens padded to 100,352.

### Where each technique splits the model

```text
                                          ┌─ Inside each of the 32 blocks (202M params) ───────┐
    ┌────────────────────────────────┐    │                                                    │
    │      Input: 2,048 tokens       │    │  Attention · 67M                                   │
CP ─┼  tokens 1-1,024 ┆ 1,025-2,048  │    │  Q, K, V, O: four 4,096 x 4,096 matrices, no GQA   │
    └───────────────┬────────────────┘    │  [■■■■■■■■■■■■■■■■ ┆ ■■■■■■■■■■■■■■■■]  32 heads   │
    ┌───────────────▼────────────────┐    │  TP=2 or Ulysses CP=2: 16 heads per GPU            │
    │     Token embedding · 411M     │    │                                                    │
    └───────────────┬────────────────┘    │  SwiGLU feed-forward · 135M                        │
    ┌───────────────▼────────────────┐    │  w1, w3: 4,096 to 11,008; w2: 11,008 to 4,096      │
    │ Blocks 1-8   · stage 1 · rank 0│    │  [════════════════ ┆ ════════════════]  11,008     │
PP ─┼╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌┤    │  TP=2: 5,504 hidden units per GPU                  │
    │ Blocks 9-16  · stage 2 · rank 1├───▶│                                                    │
PP ─┼╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌┤    │  FSDP:   the block's 202M weights are sharded over │
    │ Blocks 17-24 · stage 3 · rank 0│    │          16 GPUs, all-gathered just before it runs │
PP ─┼╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌┤    │  float8: all seven matrices run in FP8             │
    │ Blocks 25-32 · stage 4 · rank 1│    │  AC:     activations recomputed in backward        │
    └───────────────┬────────────────┘    │                                                    │
    ┌───────────────▼────────────────┐    └────────────────────────────────────────────────────┘
    │  Final norm + LM head · 411M   │
    │   loss over a 100,352 vocab    │
    └────────────────────────────────┘
    ┆ ╌  dashed = where work is divided across GPUs
```

PP cuts between blocks, TP cuts inside each block's matrices, CP cuts the sequence, and FSDP shards every block's weights but computes on whole blocks.

### Compute

A training token costs 42.9 GFLOP: 3x the 14.31 GFLOP forward pass, close to the 6N rule (43.8 GFLOP). 90% of it is the dense matmuls in the 32 blocks.

| Component | Forward GFLOP per token | Share |
| --- | --- | --- |
| Feed-forward matmuls (w1, w2, w3), 32 blocks | 8.66 | 60.5% |
| Attention projections (Q, K, V, O), 32 blocks | 4.29 | 30.0% |
| Output head (4,096 x 100,352) | 0.82 | 5.7% |
| Attention scores (QK and AV, causal, 2,048 tokens) | 0.54 | 3.8% |
| **Total forward** | **14.31** | **100%** |

- **How it was counted:** from the layer shapes, at 2 FLOPs per weight per token. With d = 4,096, f = 11,008, L = 32, V = 100,352 and s = 2,048: feed-forward L x 6df, attention projections L x 8d^2, head 2dV, and attention scores L x 2sd (causal), the only term that grows with sequence length. Elementwise ops (norms, RoPE, softmax, SwiGLU) add under 1%.
- **Check against measurement:** a step is 262,144 tokens x 42.9 GFLOP = 0.70 PFLOP per GPU. At the logged 369 TFLOPS per GPU that is 1.91 s, matching the measured 1.92 s. So the logged TFLOPs are right, and only the MFU denominator is wrong.
- **Each GPU is compute-bound:** a micro-batch multiplies an 8,192 x 4,096 activation by 4,096 x 4,096 or 4,096 x 11,008 weights, enough to keep the tensor cores busy. The question for each technique is whether it can hide its communication behind that compute.

### Memory

On the FSDP baseline, activations take about 40 of the 52.5 GB (48.9 GiB) in use per GPU, and optimizer state only 7.3 GB.

| Item | Per GPU | How it is sized |
| --- | --- | --- |
| fp32 weights, sharded | 1.8 GB | 7.30B x 4 bytes / 16 |
| fp32 gradients, sharded | 1.8 GB | 7.30B x 4 bytes / 16 |
| Adam moments, sharded | 3.6 GB | 7.30B x 8 bytes / 16 |
| Gathered block weights and gradient buffers | about 1-2 GB | one block is 0.4 GB in bf16, and FSDP prefetches the next |
| Output logits | about 3.3 GB | 8,192 tokens x 100,352 vocab x 4 bytes |
| Block activations saved for backward | about 40 GB | the remainder of the measured 52.5 GB |

- **Optimizer state:** mixed-precision AdamW keeps 16 bytes per parameter, 117 GB in total. FSDP over 16 GPUs brings it to 7.3 GB per GPU, HSDP to 29 GB, and DDP's unsharded bf16 copy to 58 GB.
- **Activations:** about 5 MB per token, in line with the usual estimate for a flash-attention layer plus SwiGLU's extra tensors. They scale with tokens per micro-batch, so halving `rank_microbatch_size` roughly halves them.
- **Full AC** keeps only each block's input (2.1 GB) and rebuilds one block's activations at a time, about 15 GB in total, matching the measured 14.8 GiB. TP and CP halve the heads, hidden units or tokens per GPU instead, bringing activations to 30-32 GiB.

### How this changes across OLMo3 sizes

From 1B to 7B, parameters and optimizer state grow 5x but the vocabulary layers only 2x, so small models are dominated by the embedding and head, and large ones by the blocks. Multipliers are relative to 7B, and all sizes share the 100,352-token vocabulary.

| Model | Width x layers | One block (x 7B) | Embedding + head (share of total) | Total params (x 7B) | Optimizer state: total / per GPU on 16 | Activations per token (x 7B) | Attention share of FLOPs at 2,048 tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 190M | 768 x 12 | 9M (0.05x) | 154M (58%) | 0.27B (0.04x) | 4 GB / 0.3 GB | 0.07x | 9.0% |
| 370M | 1,024 x 16 | 17M (0.08x) | 206M (43%) | 0.47B (0.06x) | 8 GB / 0.5 GB | 0.12x | 8.3% |
| 600M | 1,280 x 16 | 26M (0.13x) | 257M (38%) | 0.68B (0.09x) | 11 GB / 0.7 GB | 0.16x | 7.1% |
| 1B | 2,048 x 16 | 67M (0.33x) | 411M (28%) | 1.48B (0.20x) | 24 GB / 1.5 GB | 0.25x | 5.0% |
| 3B | 3,328 x 16 | 177M (0.88x) | 668M (19%) | 3.50B (0.48x) | 56 GB / 3.5 GB | 0.41x | 3.3% |
| **7B** | **4,096 x 32** | **202M (1x)** | **822M (11%)** | **7.30B (1x)** | **117 GB / 7.3 GB** | **1x** | **3.8%** |
| 13B (not run) | 5,120 x 40 | 317M (1.57x) | 1,028M (7%) | 13.7B (1.88x) | 219 GB / 13.7 GB | 1.56x | 3.1% |
| 32B (not run) | 5,120 x 64 | 488M (2.41x) | 1,028M (3%) | 32.2B (4.42x) | 516 GB / 32.2 GB | 2.50x | 2.1% |

A block is 4d^2 + 3df parameters, so it grows with width squared, while the embedding and head (2Vd) grow only with width. Activations per token scale with d x L, and the attention share of FLOPs shrinks as models widen at a fixed sequence length. Up to 1B, the vocabulary layers hold 28-58% of the weights, so FSDP overheads weigh more and PP stages would be badly unbalanced. At 32B, 32 GB of state per GPU plus 2.5x the activations of 7B would not fit in 95 GiB without AC or more GPUs. That is where TP and PP start to earn their cost, and 32B's grouped-query attention (8 KV heads) also makes CP cheaper.

## Caveats and next steps

Each variant ran once, on whichever nodes Slurm assigned, so the ranking holds but differences under about 3% (FSDP vs HSDP) do not. 200 steps measure speed and memory, not model quality.

- [ ] Find what uses about 300 GB of extra host memory under DDP + AC, with a short run that logs per-rank RSS and `numastat`, before resubmitting
- [ ] Report the PP custom-stage bug to OLMo-core, and drop our patch once the pin includes a fix
- [ ] Decide whether to run plain DDP as an out-of-memory reference
- [ ] Run float8 against FSDP for a few thousand steps to check loss parity
- [ ] Repeat the fastest variants 2-3 times to measure run-to-run noise
- [ ] Fix the GH200 MFU peak, upstream or in our own logging
- [ ] Revisit HSDP, TP and CP at larger node counts or longer sequences
