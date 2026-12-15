# Type-conversion perf: CPU fallback vs on-device FP16<->FP32 (spyre-inference)

Working notes for recording the model-level perf improvement from enabling
on-device fp16/bf16 <-> fp32 type conversions (epic #2971), measured **end to
end through spyre-inference (vLLM)**. Companion of `epic_2971_exit_message.md`
(hf-adapters measurements) and `ea_shuffle_perf.md` (EA-shuffle work on the
same branch). Date: 2026-12-09.

## What is measured

Granite 3.3 8B instruct, one Spyre card, batch size 1 (one prompt,
`max_num_seqs=1`), greedy decoding. For each prompt context length, two arms:

| arm | meaning |
|---|---|
| `cpu` (before) | `DtypeOpTable.is_supported` patched to reject the fp16/bf16 <-> fp32 pairs, so every such conversion in the compiled graph takes the pre-epic `spyre::to_dtype_cpu` fallback (device -> CPU -> convert -> device) |
| `device` (after) | unmodified torch-spyre; conversions lower to the on-device DL16TOFP32 / FP32TODL16 ops |

Arms are separate processes (the device is exclusive per process; the patch
must be installed before the model loads). Arm path is verified per run by
counted `FallbackWarning`s during build + warmup (cpu arm: 648; device arm: 0).

## Tools and protocol

- Driver: `tools/bench_model_conversion_context_ab.py` (commit `ab1ded78`),
  one subprocess of `tools/bench_model_conversion_ab.py` per (arm, context).
- Prompts are token-id prompts of **exactly** the labeled context length
  (repeated fixed sentence, tokenized and trimmed; the first sweep attempt
  used a word-count approximation that overshot and failed vLLM validation
  at >= 2K — fixed in `ab1ded78`).
- Timing protocol per run, all between `torch_spyre.streams.synchronize`
  points:
  - **warmup**: one untimed `generate(max_tokens=1)` on the real prompt
    shapes (lazy compiles land here, not in the timed numbers);
  - **TTFT**: wall time of a `generate(max_tokens=1)` (prompt processing
    plus one decode step);
  - **prefill+decode**: one `generate(max_tokens=128, ignore_eos=True)`;
    **TPOT** = (that wall time - TTFT) / 127; **latency** = its full wall
    time; **throughput** = 128 tokens over the decode phase.
- Cold Inductor caches, one compile thread (`TORCHINDUCTOR_FORCE_DISABLE_CACHES=1`,
  `TORCHINDUCTOR_COMPILE_THREADS=1`) — a warm FX graph cache would let one
  arm reuse the other's compiled code and bypass the patch.
- Environment: pod `manid2-spyre-dev-pf`, venv `/home/manid2/dt-inductor-sync/.venv`
  (vllm 0.34.0 + spyre-inference 0.6.0.dev351+main.g3e880fc6, editable),
  torch-spyre branch `mk/ea-shuffle-optimize-eval` @ `ab1ded78`, model
  `ibm-granite/granite-3.3-8b-instruct` (served fp16), `HF_HUB_CACHE=/home/manid2/hub`.

## Chunked prefill at >= 8K (protocol note — review)

The single-chunk 8K prefill **OOMs on the device arm**: the paged-attention
prefill working set plus the on-device fp32 conversion intermediates exceed
the 16 GB device memory region (allocation of 738 MB failed with 249 MB
free; the cpu arm fits because its conversion intermediates never
materialize on device). All collected context lengths (8K, 16K, 32K)
therefore run with `--max-num-batched-tokens 2048`, i.e. 2048-token chunked
prefill, identically in both arms so the A/B stays exact; TTFT covers all
chunks. The single-chunk cpu-arm 8K result is kept at
`/tmp/conv_ctx_bench/cpu_8192_singlechunk.json` for reference.
Alternatives not taken (yet): `HBM_POOL_PLANNING=1` for the intermediates.

## Results

Context lengths >= 8K only (per review, 2026-12-09; shorter contexts are
ignored). All runs use 2048-token chunked prefill (see protocol note).
**Status: complete — 8K, 16K, 32K collected (2026-12-09).**

Headline (per context): prefill = TTFT speedup; decode = decode-stage
speedup over 128 output tokens.

| Context | Prefill (TTFT) | Decode stage | End-to-end latency |
|---|---:|---:|---:|
| 8K | **3.47x faster** (1.96 -> 0.57 s) | **1.35x faster** (33.30 -> 24.61 s) | **1.40x faster** (35.26 -> 25.18 s) |
| 16K | **3.17x faster** (2.78 -> 0.88 s) | **1.34x faster** (35.44 -> 26.48 s) | **1.40x faster** (38.22 -> 27.36 s) |
| 32K | **2.27x faster** (3.43 -> 1.51 s) | **1.29x faster** (38.16 -> 29.63 s) | **1.34x faster** (41.59 -> 31.14 s) |

### Model prefill stage (time to first token)

| Context | CPU | Spyre | Speedup |
|---|---:|---:|---:|
| 8K (8192) | 1.96 s | **0.57 s** | **3.47x** |
| 16K (16384) | 2.78 s | **0.88 s** | **3.17x** |
| 32K (32768) | 3.43 s | **1.51 s** | **2.27x** |

### Model decode stage (128 output tokens)

| Context | CPU | Spyre | Speedup |
|---|---:|---:|---:|
| 8K (8192) | 33.30 s | **24.61 s** | **1.35x** |
| 16K (16384) | 35.44 s | **26.48 s** | **1.34x** |
| 32K (32768) | 38.16 s | **29.63 s** | **1.29x** |

### Throughput (tokens/sec, decode)

| Context | CPU | Spyre | Speedup |
|---|---:|---:|---:|
| 8K (8192) | 3.84 | **5.20** | **1.35x** |
| 16K (16384) | 3.61 | **4.83** | **1.34x** |
| 32K (32768) | 3.35 | **4.32** | **1.29x** |

### TPOT (time per output token)

| Context | CPU | Spyre | Speedup |
|---|---:|---:|---:|
| 8K (8192) | 262 ms | **194 ms** | **1.35x** |
| 16K (16384) | 279 ms | **209 ms** | **1.34x** |
| 32K (32768) | 300 ms | **233 ms** | **1.29x** |

### End-to-end request latency (prefill + 128 output tokens)

| Context | CPU | Spyre | Speedup |
|---|---:|---:|---:|
| 8K (8192) | 35.26 s | **25.18 s** | **1.40x** |
| 16K (16384) | 38.22 s | **27.36 s** | **1.40x** |
| 32K (32768) | 41.59 s | **31.14 s** | **1.34x** |

### Run detail

| | CPU arm | device arm |
|---|---:|---:|
| 8K: FallbackWarnings (build + warmup) | 1134 | 0 |
| 8K: build (load + compile, untimed) | 173.3 s | 165.5 s |
| 8K: warmup generate (untimed) | 43.0 s | 10.2 s |
| 16K: FallbackWarnings | 1782 | 0 |
| 32K: FallbackWarnings | 3078 | 0 |

Unlike the hf-adapters campaign (where decode was ~parity and the win was
prefill-only), the spyre-inference decode loop also benefits: with the
conversions kept in-graph on device, every decode step avoids the
fallback round trips (1134 at 8K, 1782 at 16K, 3078 at 32K), so the
decode stage improves 1.29-1.35x on top of the 2.27-3.47x prefill win.
The prefill speedup shrinks as context grows (3.47x at 8K -> 2.27x at
32K): the conversion fallback cost is per-chunk fixed overhead while the
attention compute that both arms share grows with context, so the
conversion share of prefill dilutes.

## Raw data

Per-run JSON + logs on the pod in `/tmp/conv_ctx_bench/`
(`<arm>_<ctx>.json`, `<arm>_<ctx>.log`), collated by
`tools/bench_model_conversion_context_ab.py --collate-only`.
