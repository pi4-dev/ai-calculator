# TrainScope — LLM Training Time Calculator

[Open TrainScope](https://pi4-dev.github.io/trainscope/)

Estimate wall-clock time, GPU-hours, cost and memory requirements for full pretraining or full fine-tuning of dense and mixture-of-experts (MoE) transformers. Compare cluster sizes and see how scaling efficiency affects runtime.

TrainScope runs entirely in your browser. The single HTML file works offline, with no build step, backend, telemetry or external dependencies.

## Run locally

Open `index.html` in a browser or copy it to a static web server. The page also works under a subpath.

### Docker Compose

Run these commands in a terminal:

```bash
git clone https://github.com/pi4-dev/trainscope.git
cd trainscope
docker compose up -d
```

Open <http://127.0.0.1:8080/> on the host. To use a different port, set `PORT=8090` in `.env`.

The default loopback binding limits access to the host. To provide LAN access, use a reverse proxy or change the bind address. If the proxy runs in a separate container, connect it to the same Docker network and use `http://trainscope:80`. TrainScope has no built-in authentication. For production, pin the nginx image to a verified digest.

## Example

The default scenario uses 80 B300 GPUs with eight GPUs per NVLink domain. It trains a 70B dense model in BF16 for one epoch on one trillion tokens. Enter **1,000** in the tokens field for one trillion tokens per epoch, or **1** for one billion.

With 45% model FLOPs utilization (MFU) per domain and 95% scaling efficiency for each doubling of the domain count, the estimate is **71.16 days** at about **162,643 tokens/s**. These values illustrate the model's assumptions. Calibrate them against your workload before reserving hardware.

- **Add to comparison** saves the current scenario in the table. Change the inputs and add another scenario to compare them. Refreshing or closing the page clears the table.
- **Export JSON** saves one scenario. **Load** recalculates the result from the saved inputs. Version 2 stores inputs in `p` and results in `r`. Version 1 exports, including Polish-language profiles, are supported.
- **Measured** uses the aggregate throughput of the entire cluster. Match the model, sequence length, batch size, precision, TP/PP/DP/EP layout and hardware. Measure again after changing the setup. The calculator does not extrapolate measured throughput to other GPU counts.

## Reference models

Choose **Reference model** or expand **Compare all 11 reference models** below the estimated duration. Each model name in the comparison loads its dimensions. The catalog holds your dataset, sequence length, hardware, precision, MFU and parallelism settings fixed. It does not reproduce the original training run. Measured mode requires a fresh measurement after changing the model, so it does not offer cross-model estimates.

| Load in Advanced | Total (B) | Active (B) | Layers | Hidden size | Routed experts / top-k | Source |
|---|---:|---:|---:|---:|---|---|
| [Llama 3.1 8B](https://pi4-dev.github.io/trainscope/?mode=advanced&model=llama8) | 8 | 8 | 32 | 4096 | Dense | [Meta](https://arxiv.org/abs/2407.21783) |
| [Bielik-11B-v2.3-Instruct](https://pi4-dev.github.io/trainscope/?mode=advanced&model=bielik11) | 11.17 | 11.17 | 50 | 4096 | Dense | [SpeakLeash](https://huggingface.co/speakleash/Bielik-11B-v2.3-Instruct/blob/main/config.json) |
| [Llama 3.1 70B](https://pi4-dev.github.io/trainscope/?mode=advanced&model=llama70) | 70 | 70 | 80 | 8192 | Dense | [Meta](https://arxiv.org/abs/2407.21783) |
| [Llama 3.1 405B](https://pi4-dev.github.io/trainscope/?mode=advanced&model=llama405) | 405 | 405 | 126 | 16384 | Dense | [Meta](https://arxiv.org/abs/2407.21783) |
| [Qwen3-8B](https://pi4-dev.github.io/trainscope/?mode=advanced&model=qwen8) | 8.2 | 8.2 | 36 | 4096 | Dense | [Qwen](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) |
| [Qwen3-32B](https://pi4-dev.github.io/trainscope/?mode=advanced&model=qwen32) | 32.8 | 32.8 | 64 | 5120 | Dense | [Qwen](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json) |
| [Qwen3-30B-A3B](https://pi4-dev.github.io/trainscope/?mode=advanced&model=qwen30) | 30.5 | 3.3 | 48 | 2048 | 128 / 8 | [Qwen](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) |
| [Mixtral 8×7B](https://pi4-dev.github.io/trainscope/?mode=advanced&model=mix7) | 47 | 13 | 32 | 4096 | 8 / 2 | [Mistral](https://docs.mistral.ai/models/model-cards/mixtral-8x7b-0-1) |
| [Mixtral 8×22B](https://pi4-dev.github.io/trainscope/?mode=advanced&model=mix22) | 141 | 39 | 56 | 6144 | 8 / 2 | [Mistral](https://docs.mistral.ai/models/mixtral-8x22b-0-1-0-3) |
| [Qwen3-235B-A22B](https://pi4-dev.github.io/trainscope/?mode=advanced&model=qwen235) | 235 | 22 | 94 | 4096 | 128 / 8 | [Qwen](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/main/config.json) |
| [DeepSeek-V3](https://pi4-dev.github.io/trainscope/?mode=advanced&model=deepseek) | 671 | 37 | 61 | 7168 | 256 / 8 | [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) |

Parameter counts are rounded. Bielik uses 11.17B based on [11,168,796,672 stored parameters](https://huggingface.co/api/models/speakleash/Bielik-11B-v2.3-Instruct), with 8 KV heads and 32 query heads. KV width uses KV heads × head dimension / hidden size. For DeepSeek-V3, the CP estimate uses (512 latent + 64 rotary) / 7168 as a proxy for compressed width. It does not simulate MLA or predict the actual exchange strategy. The first three DeepSeek-V3 layers are dense. Routed expert share is estimated as 3 × routed layers × expert count × hidden size × expert intermediate size divided by the total parameter count. Shared experts remain in the shared parameter pool.

Changing model dimensions switches to **Custom model**. Earlier JSON files load as custom scenarios. The catalog checks the current EP degree against the number of routed experts. When state alone exceeds HBM, try a different sharding strategy or layout. A memory fit is not a guarantee of framework compatibility or sufficient activation memory.

## How the estimate works

### Simple mode: compute and scaling

Let `N` be the active parameter count per token and `T` the total number of tokens across all epochs. Training work is approximately `6 × N × T` FLOPs. The interface uses billions for both parameter and token counts.

- `G` is the GPU count and `D = ceil(G / domain size)` assumes compact placement. Use the full NVLink domain size, such as 72 for NVL72, even if a compute tray contains fewer GPUs. Use 1 for independent GPUs without a scale-up fabric.
- Effective FLOP/s equals `G × dense peak TFLOPS per GPU × 10¹² × domain MFU × s^log₂(D)`. The formula uses fractions for MFU and scaling efficiency `s`. Enter percentages in the interface.
- Doubling the number of full domains multiplies throughput by `2s`. Estimate `s` as `TPS(2D) / (2 × TPS(D))`, where TPS means tokens per second. The ideal curve uses `s = 1`. Partial domains can cause discontinuities.
- If the model requires multiple domains, estimate local MFU from a multi-domain run using `6 × N × TPS / (G × peak FLOP/s per GPU × s^log₂(D))`. Using cluster-wide MFU as local MFU would count scaling losses twice.

### Memory and checkpoints (Simple and Measured)

Training state in bytes equals total parameters × bytes per parameter × state multiplier. MoE uses all parameters for memory and active parameters for compute. Memory units are decimal.

The default assumes full sharding at 18 bytes per parameter. BF16 weights use 2 bytes, FP32 gradients use 4, FP32 master weights use 4 and AdamW moments use 8. For Megatron's distributed optimizer with replicated weights and gradients, use a multiplier of `(6 × DP + 12) / 18`. Selecting FP8 changes peak throughput while retaining the configured state size. The default 30% HBM reserve covers activations, buffers and fragmentation.

### Time and cost

Without failures, wall-clock time equals `(compute time + blocking checkpoint time) / other availability`. A year represents 365 days. The calculator counts writes after each full interval of active training before the end of the run. It excludes the final export. The default checkpoint stores one copy without gradients at 14 bytes per parameter. Write speed is the effective aggregate throughput of the storage system. Other availability covers planned maintenance and queueing, not failures.

If measured throughput already includes downtime or checkpoint writes, set availability to 100% or the checkpoint interval to 0, respectively. Cost covers all reserved GPU-hours. Set the price to 0 to omit cost.

### Failures and recovery

**Failures and recovery** models interruptions explicitly. Choose a profile, then tune any field; editing a field switches the profile to **Custom**.

| Profile | MTBF per GPU (h) | Restart (min) | Blocking write | Basis |
|---|---:|---:|---:|---|
| None · failure-free | — | — | 100% | Legacy behavior |
| Meta Llama 3 405B · H100 (2024) | 50,677 | 15 | 100% | MTBF from 419 unexpected interruptions in 54 days on 16,384 GPUs ([Llama 3](https://arxiv.org/abs/2407.21783), §3.3.4). Restart time is an assumption. |
| Mature cluster · async checkpoints | 100,000 | 5 | 10% | Assumption |
| New cluster · burn-in | 15,000 | 30 | 100% | Assumption |

- Cluster failure rate `λ = GPU count / MTBF per GPU`. Larger clusters fail more often, so the scaling chart includes this effect.
- Blocking write `δ = checkpoint size / write speed × blocking share`. Asynchronous saves still need the full write `size / write speed` before the next save starts.
- Each segment of `w` hours (work plus `δ`) takes `e^(λR) × (e^(λw) − 1) / λ` on average, where `R` is the restart time ([Daly 2006](https://doi.org/10.1016/j.future.2004.11.016)). The final segment has no write. Other availability is applied afterward.
- **Optimal (Young/Daly)** sets the interval to `√(2δM) × (1 + √(δ/2M)/3 + δ/(18M)) − δ` with `M = 1/λ`, and at least one full write. **Fixed interval** uses the checkpoint interval; 0 means a failure restarts the whole run.
- Results show expected interruptions, restart time, lost work and goodput (compute time / wall time). If goodput would fall below 1%, the calculator reports an error instead of a time.
- The model assumes independent exponential failures. It excludes infant mortality, correlated failures (switch, PDU, cooling), stragglers, loss-spike rollbacks and waiting for spare nodes. Fold these into MTBF and restart time or calibrate from your own incident logs.

Exports use version 3. Versions 1 and 2 load failure-free with a fixed interval.

## Advanced network model

[Open Advanced mode](https://pi4-dev.github.io/trainscope/?mode=advanced). The normal URL still opens Simple mode. Advanced replaces the Simple scaling factor with an explicit scale-out time estimate. Measured bypasses both estimates.

### Compare one and two active planes

1. Start with the 80 × B300 scenario. Keep eight GPUs per NVLink domain, TP 8, PP 1, CP 1, DP 10, ZeRO-1, global batch 80, microbatch 1 and sequence length 8,192.
2. Select **Spectrum-X · 2 × 400G**, then **Add to comparison**.
3. Set **Active planes** to 1 and add a second scenario. This assumes the job continues without a restart or recovery delay. It does not predict whether the transport supports failover.

| Model output | Both planes | One plane |
|---|---:|---:|
| Nominal line rate per GPU | 800 Gb/s | 400 Gb/s |
| Effective payload rate per GPU | 680 Gb/s | 340 Gb/s |
| Off-domain traffic per GPU per step | 31.5 GB | 31.5 GB |
| Estimated duration | 62.33 days | 64.62 days |

These examples assume 45% domain MFU, 85% payload efficiency, 3 µs latency per remote round, 65% overlap, no contention and no checkpoints. They are model outputs, not benchmark results. Simple mode uses a different scaling assumption, so compare networks within Advanced mode.

### Fabric inputs

Profiles populate per-plane speed and plane count. Two profiles with identical inputs produce the same result. Set measured latency and efficiency for each transport. A NIC with two 400 Gb/s planes counts as one NIC at 400 Gb/s per plane. A 400 Gb/s NIC shared by two GPUs counts as 0.5 NIC per GPU.

- Nominal line rate per GPU = speed per plane × active planes × NICs per GPU.
- Payload rate = nominal × efficiency × (1 − contention) / (1 + cross-leaf fraction × (oversubscription − 1)). Percentages enter the formulas as fractions.
- Single-tier traffic stays on the switch. For two or three tiers, enter the path-wide oversubscription and end-to-end latency, including all hops. Tier count alone adds no fixed delay. Rail optimization selects a separately editable cross-leaf fraction. The 15% and 80% examples are placeholders, not hardware specifications.
- The bandwidth sweep changes only nominal Gb/s per GPU. Required rates solve for the maximum permitted exposed network share of step time, holding all other inputs fixed. The aggregate is summed endpoint injection capacity, not bisection bandwidth. A latency-limited result means no finite bandwidth meets the target under the assumptions.

### Rank placement and traffic

DP = GPU count / (TP × PP × CP). EP divides DP. Rank order from fastest to slowest is TP, CP, EP, remaining DP and PP. Domains contain consecutive ranks. A ring uses adjacent ranks including wraparound, PP uses adjacent stages without wraparound, and EP uses all distinct pairs. Each row reports the mean sent volume per GPU crossing domain boundaries. The same remote fraction scales the latency rounds. Local transfers are included in domain MFU.

Let A = 2 × global batch × sequence length × hidden size / (DP × CP) bytes, L = layers / PP and M = global batch / (DP × microbatch). The following volumes precede filtering by the remote fraction.

| Operation | Assumption per optimizer step |
|---|---|
| TP | Four ring AllReduces per layer, each with volume A × 2(TP − 1)/TP across M microbatches |
| PP | Forward and backward point-to-point sends of replicated activations, averaging 2A × (PP − 1)/PP |
| CP | Three ring passes over sharded keys and values, 3L × 2A × KV width fraction × (CP − 1)/TP |
| EP | Four dispatch/combine exchanges, 4L × MoE layer fraction × A × top-k × (EP − 1)/(EP × TP) |
| DP | Shared parameters synchronize across DP × CP ranks. Expert parameters synchronize across DP × CP / EP ranks. Each group of n ranks sends its BF16 parameter volume per TP/PP/EP shard × (n − 1)/n × passes. |

DDP and ZeRO-1/2 assume two passes per update with gradient accumulation and BF16 communication. ZeRO-3 assumes two parameter gathers and one gradient reduce-scatter per microbatch, with resharding and one communication group per layer per parameter class. Other modes bucket synchronization by the specified MB. Activation and communication widths stay at two bytes even for FP8 compute. Memory assumes 18 bytes per parameter before sharding. Replicated bytes per parameter are 18, 6, 2 and 0 respectively for DDP, ZeRO-1, ZeRO-2 and ZeRO-3. Remaining bytes are sharded within each group.

### Step time and limitations

- C = 6 × active parameters × global batch × sequence length / (GPU count × peak FLOP/s per GPU × local MFU). Local MFU must exclude scale-out communication and pipeline bubbles.
- Pipeline idle time = C × (PP − 1) / M for a balanced, non-interleaved pipeline.
- Network time W = remote bytes / payload bytes per second + remote rounds × latency. Exposed time E = W − overlap × min(C, W).
- Step time = C + pipeline idle time + E. Network overhead = E / step time. Fractional final steps are prorated. Checkpoints and downtime are applied afterward.
- The bottleneck label identifies the largest modeled step component. Insufficient aggregate HBM overrides it. Mean-rank estimates cannot resolve hot links, collective algorithm selection, routing imbalance, contention bursts or the slowest pipeline stage. Match layer counts, expert routing and layout to the real model. Validate predicted throughput using a representative training run.

References for the modeling assumptions: [NCCL Tests bandwidth definitions](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md), [Megatron Core parallelism guide](https://docs.nvidia.com/megatron/parallelism-guide) and [ZeRO](https://arxiv.org/abs/1910.02054). The formulas above are TrainScope approximations.

## Limitations

Aggregate HBM is an initial capacity check. Validate layer placement, activation memory and parallelism on each GPU. Context length, MoE all-to-all traffic, FlashAttention, recomputation, pipeline bubbles, oversubscription and network topology can affect throughput. Account for these effects through MFU and scaling efficiency or use a measurement. Recalibrate MFU when switching to FP8. This model excludes inference, LoRA, QLoRA and offloading.

## References and hardware profiles

- [Chinchilla](https://arxiv.org/abs/2203.15556) — approximate training FLOPs.
- [Megatron Core](https://docs.nvidia.com/megatron/dist-optimizer) — optimizer memory requirements.
- [Exemplar Performance](https://github.com/dsx-ai-factory/exemplar-performance#peak-theoretical-throughput) — dense peak throughput for MFU. H200 SXM uses the same compute peak as H100 SXM.
- [NVIDIA HGX](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components), [H200](https://www.nvidia.com/en-us/data-center/h200/) and [H100](https://www.nvidia.com/en-us/data-center/h100/) — nominal memory. The B300 profile uses 288 GB from the HGX reference architecture. Adjust available HBM and dense peak throughput for the actual SKU and power limits.

## Tests

Run with Node.js 22 or later. No npm dependencies are required.

```bash
node --test test.mjs
```
