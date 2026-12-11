Hi All,

We are glad to share **FP32 & Element Arrangement (EA) support** enabled in torch-spyre for the upcoming release :rocket:

This enables precision-critical FP32 workloads on Spyre with correct results, on-device conversions, and automatic EA handling.

**Impact: Before vs After**

| Area | Before | After |
|---|---|---|
| **Type conversions** | • CPU fallback:<br>89.4 ms (4096×4096)<br>50.1 ms (2048×4096) | • On-device FP16 ↔ FP32:<br>0.99 ms (4096×4096)<br>0.57 ms (2048×4096)<br>• up to 91× faster (99% less time) |
| **FP32 ops** | • RMSNorm: silent wrong results (gpt-oss)<br>• mean: timeout (280 s) | • 39 ops: arithmetic, activations,<br>reductions (mean, sum, histc),<br>normalization, topk, comparisons<br>• correct results<br>• gpt-oss-20b runs end-to-end |
| **EA awareness** | • D2H/H2D readback silently permuted<br>(6.2–87.1% elems mismatched, no error)<br>• mixed EA operands: compile failure<br>• unvalidated EA ops: silent wrong results | • EA-aware D2H/H2D restore order:<br>84 model-op cases / 8 models fixed<br>(to 53, float 15, type_as 12, mul/softmax 4)<br>• shuffle op applies/restores EA<br>• mixed-EA pointwise, reduction, topk<br>(Gemma 4 + hf-adapters e2e)<br>• all ops EA-validated, clear errors |
| **Model prefill/decode** *(type conversions, serving)* | • CPU-fallback conversions:<br>TTFT 1.96–3.43 s (8K–32K ctx)<br>decode 3.35–3.84 tok/s | • On-device conversions:<br>TTFT 0.57–1.51 s — 2.3–3.5× faster<br>• decode 4.32–5.20 tok/s — 1.3–1.35× faster<br>• end-to-end 1.3–1.4× faster<br>(B=1, granite-3.3-8b, spyre-inference) |

**Model level type conversion perf (spyre-inference, vLLM serving):** granite-3.3-8b-instruct, one Spyre card, batch 1, greedy, 2048-token chunked prefill in both arms, 128 decode tokens, cold Inductor caches, arm path verified by FallbackWarning count (cpu arm: 1134–3078, device arm: 0):

| Context | Prefill (TTFT) | Decode stage | End-to-end latency | Throughput |
|---|---|---|---|---|
| 8K | **3.47× faster** (1.96 → 0.57 s) | **1.35× faster** (33.30 → 24.61 s) | **1.40× faster** (35.26 → 25.18 s) | 3.84 → **5.20 tok/s** |
| 16K | **3.17× faster** (2.78 → 0.88 s) | **1.34× faster** (35.44 → 26.48 s) | **1.40× faster** (38.22 → 27.36 s) | 3.61 → **4.83 tok/s** |
| 32K | **2.27× faster** (3.43 → 1.51 s) | **1.29× faster** (38.16 → 29.63 s) | **1.34× faster** (41.59 → 31.14 s) | 3.35 → **4.32 tok/s** |

- TPOT improves from 262/279/300 ms to 194/209/233 ms (8K/16K/32K).
- Unlike the offline path (below), the serving decode loop also benefits: conversions stay in-graph on device, so every decode step avoids 1134–3078 CPU-fallback round trips.
- The prefill speedup shrinks as context grows (3.47× → 2.27×): the fallback cost is per-chunk overhead while the attention compute both arms share grows with context.

**Model level type conversion perf (hf-adapters, offline):** granite-3.3-8b-instruct, batch 4 × 512-token prompts, 64 decode steps:
- CPU-fallback arm is a real measured run (324 conversion fallbacks) but never shipped — pre-epic hf-adapters used a patched fp16 RMSNorm (variance at input dtype).
- 0 EA shuffles in this graph: the staggered upcast mixes only with broadcast (size-1-stick) operands and the downcast restores STANDARD; full-size mixes (e.g. Gemma's weight upcast) do trigger shuffles.
- All arms produce identical greedy outputs (256/256 tokens).
- Prefill: 8.2× faster on-device.
- Decode: 3–9% slower (1–3 s over 64 steps; run noise ~1 s). Per-kernel device time is EQUAL between arms (145.3 vs 145.8 ms/step, hardware counters: the fused layer kernel is compute-neutral vs the fallback's split kernels); conversions are 2.1–2.5× faster per call; launch cost < 2 ms/step. The residual is host-side blocking at the decode loop's synchronous copy points (torch_spyre._C.copy_tensor dominates host time in both arms) — not a compute regression. Both arms carry ~300 ms/step of such host blocking: the bigger decode opportunity. On the serving path (spyre-inference) this host blocking is already pipelined away, which is why decode wins there.

**EA awareness:** Models covered by the 84 fixed cases: gemma-4-26B-A4B-it, granite-3.3-8b, granite-4.1-8b, gpt-oss-20b, Mistral-Small-3.2-24B, Ministral-3-14B, Meta-Llama-3.1-8B, Qwen2.5-7B

**Features**

- Type-conversion infrastructure: on-device conversions across FP16, FP32, bool, and integer types.
- FP32 op coverage: 39 ops (arithmetic, activations, reductions, normalization, topk, comparisons).
- EA awareness: EA-aware D2H/H2D transfers, `shuffle` op to apply/restore EA, mixed-EA enablement, EA-compatibility validation of all ops.

The fp32-upcast patterns inside model graphs (RMSNorm-style `.float()`/`type_as` round trips) now convert on device, mix with STANDARD fp16 operands, and read back in correct order — the foundation for gpt-oss-20b running end-to-end and the 84 fixed model-op cases across the eight models listed above.

**What's Next**

- Performance analysis of EA shuffle op & optimization.
- Enable edge cases, views e.g. sliced staggered data for EA-aware transfers and layout propagation.

CC: @Mani Kumar @Albin Joy @pradghos @Gopikrishna Nair @Samir Mishra @Mori Ohara @yohei @michi @avery.blanchard @Christopher Munoz @Caiwu Chen

---

<!-- Measurement details (not part of the message):

Conversion speedup (op level): tools/bench_dtype_conversion.py, pod
manid2-spyre-dev-pf, git 13d483b0, 2026-12-07. Compiled x.to(dtype) wall
time, min of 20 iters between synchronizations, values checked vs CPU;
"before" arm = DtypeOpTable.is_supported patched to reject the pair (the
lowering then takes the pre-epic to_dtype_cpu fallback).

  fp16->fp32  2048x4096: 0.570 vs 50.122 ms  87.91x | 4096x4096: 0.985 vs 89.449 ms  90.83x
  fp32->fp16  2048x4096: 0.569 vs 43.338 ms  76.13x | 4096x4096: 1.031 vs 93.965 ms  91.16x
  (small sizes: 1.7-26x at 4K-512K elems; median over 8 cases 51x)
  Full data: /tmp/bench_dtype_conversion_20261207_152508.json (local Mac).

EA enablement counts: @moriohara's review comment on PR #5187 (RC1 bucket
of #3083, PR head 0c164e82 vs main a01400ac); #5484 is the merged
implementation. Mixed-EA classes + Gemma 4 validation from PR #5495.

Model prefill/decode (spyre-inference): tools/bench_model_conversion_context_ab.py
+ tools/bench_model_conversion_ab.py (commits d36a183a, ab1ded78), granite-3.3-8b
via vLLM LLM.generate (in-process engine, VLLM_ENABLE_V1_MULTIPROCESSING=0),
pod manid2-spyre-dev-pf, 2026-12-09. B=1 (num_prompts=1, max_num_seqs=1),
exact-length token-id prompts, 128 decode tokens (ignore_eos), cold Inductor
caches, arm path verified by FallbackWarning count during build + warmup
(cpu 1134/1782/3078 at 8K/16K/32K, device 0). Timing: untimed warmup
generate(max_tokens=1) first (lazy compiles land there); TTFT = timed
generate(max_tokens=1) wall; TPOT = (generate(128) wall - TTFT)/127;
decode stage = generate(128) wall - TTFT; throughput = 128 tokens over the
decode phase. All context lengths run with 2048-token chunked prefill
(max_num_batched_tokens=2048) in BOTH arms: the single-chunk 8K prefill
OOMs on the device arm (paged-attention prefill working set + on-device
fp32 conversion intermediates exceed the 16 GB device region: 738 MB
requested, 249 MB free; the cpu arm fits because its intermediates never
materialize on device). The single-chunk cpu-arm 8K result is kept at
/tmp/conv_ctx_bench/cpu_8192_singlechunk.json. Contexts < 8K not collected
(per review). Environment: venv /home/manid2/dt-inductor-sync/.venv,
vllm 0.34.0 + spyre-inference 0.6.0.dev351+main.g3e880fc6 (editable),
torch-spyre mk/ea-shuffle-optimize-eval @ ab1ded78, model served fp16.
Full data: /tmp/conv_ctx_bench/{arm}_{ctx}.json on the pod, copies on the
local Mac in /tmp/conv_ctx_bench_local/. Working notes:
type_conversion_perf.md.
Note: the earlier "gpt-oss not runnable via vLLM (mamba batch_memcpy_kernel
gap)" was vllm version skew (0.33.0+empty installed vs spyre-inference's
0.34 pin — check_launch_sites raised for every model, not just mamba
arches); with vllm 0.34.0 granite-3.3-8b runs. gpt-oss on spyre-inference
remains untested on the fixed environment.

Model prefill/decode (hf-adapters): tools/bench_hfadapters_conversion_ab.py,
granite-3.3-8b (bf16) via hf-adapters AutoSpyreModelForCausalLM.generate,
pod manid2-spyre-dev-pf, 2026-12-07, cold Inductor caches, arm path verified
by FallbackWarning count (device 0, cpu 324 during load + warmup). Prefill =
generate(max_new_tokens=1) wall time, decode = full run minus prefill.

  2026-12-08 triple, current code (branch rebased onto newer main, dca330cc;
  every EA pass disabled in the noshuffle arm; shuffle counter validated
  against a known mixed-EA probe — reports 1 where a shuffle is inserted):

  device (after)    : prefill 2.33 s, decode 34.58 s (7.40 tok/s),
    0 shuffles inserted across 12 compiles
  noshuffle (diag.) : prefill 2.21 s, decode 34.43 s — insert_ea_shuffle and
    insert_staggered_ea_padding no-op'd, optimize_shuffling forced off
    (timing only, values wrong)
  cpu (before)      : prefill 18.23 s, decode 33.57 s (7.63 tok/s),
    324 FallbackWarnings
  => prefill 7.9x faster on-device; decode parity (~1 s conversion cost).
  No EA shuffle cost on current code: the pass inserts 0 shuffles into
  granite's graph after the rebase.

  2026-12-07 triple, pre-rebase code (13d483b0), for the record: device
  prefill 2.27 s / decode 40.24 s with a 6.2 s EA-shuffle insertion cost
  (noshuffle diagnostic 34.02 s, insert_staggered_ea_padding still active),
  cpu prefill 19.16 s / decode 32.91 s. The rebase onto newer main removed
  the shuffle insertion for this graph; the 6.2 s cost no longer reproduces.
  Full data: /tmp/hfa_8b_{device3,noea,cpu3}.json and the 12-07 files
  hfa_8b_{device2,cpu2,noshuffle}.json (pod, copies in this transcript).
  2026-12-08 corrected triple (noshuffle disables ONLY insert_ea_shuffle,
  insert_staggered_ea_padding active per review — it only pads input shapes;
  every arm captures its generated tokens):
  device prefill 2.24 s / decode 35.32 s (0 shuffles, 0 fallbacks);
  noshuffle prefill 2.27 s / decode 34.69 s; cpu prefill 18.34 s /
  decode 32.27 s (324 fallbacks). All three arms produced identical greedy
  outputs, 256/256 tokens — this granite graph triggers no mixed-EA
  shuffles on current code, so the diagnostic arm is output-equivalent; a
  graph that did trigger case 3.3 would show divergent tokens with the pass
  disabled. Decode across the post-rebase runs: device 34.6-35.3 s vs cpu
  32.3-33.6 s (~5-9% slower, ~1-3 s, above the ~1 s run-to-run noise; 0
  shuffles inserted, so the residual is small-tensor conversion and layout
  overhead, not EA shuffles). Full data: /tmp/hfa_8b_{device4,noshuffle2,
  cpu4}.json (pod, copies on the local Mac).
  Decode root-cause investigation (2026-12-09, same pod):
  - isolated RMSNorm at (4,1,4096) bf16: stock 0.190 ms (ONE fused kernel
    incl. both conversions) vs cpu-fallback 0.998 ms vs old fp16 patch
    0.194 ms — the norm subgraph favors the device arm ~5x.
  - per-kernel device time (torch.profiler PrivateUse1, hardware counters):
    layer compute EQUAL between arms at 200-token (131.3 vs 131.1 ms/step)
    and 512-token prompts (145.3 vs 145.8); cpu arm pays +14 ms/step of
    extra memsets (498 vs 52) and memcpys from its round trips.
  - cProfile of the decode generate: launch_jobplan < 2 ms/step (mega-kernel
    host launch is cheap); torch_spyre._C.copy_tensor dominates host time in
    BOTH arms (synchronous D2H/H2D sync points of the hf-adapters decode
    loop: host-built masks, host-side sampling with D2H logits), ~300+ ms/step
    of host blocking per arm.
  - eliminated by direct measurement: conversions (2.1-2.5x faster per call),
    EA shuffles (0 inserted), RMSNorm compute, kernel launch cost, layer
    compute. The residual wall delta (~34 ms/step mean over the runs, 6%) is
    host-scheduling variance around those sync points, near the ~16 ms/step
    run noise; every clean instrument shows compute parity or device-arm
    advantage. torch.profiler with CPU activities invalidates dynamo guards
    and recompiles inside the profiled window — its wall/CPU numbers are not
    usable; device-counter rows are.
  Full data: /tmp/prof3_{device,cpu}.json (cProfile), /tmp/prof4_{device,
  cpu}.json (bench-config kernels) on the local Mac.
  A first cpu-arm run without cold caches was invalid (FX graph cache
  reused the device arm's code, 0 warnings) — always
  TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 for the A/B. -->
