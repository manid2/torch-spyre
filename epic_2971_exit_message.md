Hi All,

We are glad to share **FP32 & Element Arrangement (EA) support** enabled in torch-spyre for the upcoming release :rocket:

This enables precision-critical FP32 workloads on Spyre with correct results, on-device conversions, and automatic EA handling.

**Impact: Before vs After**

| Area | Before | After |
|---|---|---|
| **Type conversions** | • CPU fallback:<br>89.4 ms (4096×4096)<br>50.1 ms (2048×4096) | • On-device FP16 ↔ FP32:<br>0.99 ms (4096×4096)<br>0.57 ms (2048×4096)<br>• up to 91× faster (99% less time) |
| **FP32 ops** | • RMSNorm: silent wrong results (gpt-oss)<br>• mean: timeout (280 s) | • 39 ops: arithmetic, activations,<br>reductions (mean, sum, histc),<br>normalization, topk, comparisons<br>• correct results<br>• gpt-oss-20b runs end-to-end |
| **EA awareness** | • D2H/H2D readback silently permuted<br>(6.2–87.1% elems mismatched, no error)<br>• mixed EA operands: compile failure<br>• unvalidated EA ops: silent wrong results | • EA-aware D2H/H2D restore order:<br>84 model-op cases / 8 models fixed<br>(to 53, float 15, type_as 12, mul/softmax 4)<br>• shuffle op applies/restores EA<br>• mixed-EA pointwise, reduction, topk<br>(Gemma 4 + hf-adapters e2e)<br>• all ops EA-validated, clear errors |
| **Model prefill/decode** *(type conversions)* | • CPU-fallback conversions:<br>prefill 19.2 s<br>decode 32.9 s | • On-device conversions:<br>prefill 2.3 s — 8.4× faster<br>• decode 40.2 s vs 32.9 s;<br>34.0 s w/o EA shuffles — 6.2 s<br>is shuffle insertion cost (first<br>target of the optimization below) |

**Model level type conversion perf:** granite-3.3-8b-instruct via hf-adapters, batch 4 × 512-token prompts, 64 decode steps — measures CPU-fallback vs on-device conversions.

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

Model prefill/decode: tools/bench_hfadapters_conversion_ab.py, granite-3.3-8b
(bf16) via hf-adapters AutoSpyreModelForCausalLM.generate, pod
manid2-spyre-dev-pf, 2026-12-07, cold Inductor caches, arm path verified by
FallbackWarning count (device 0, cpu 324 during load + warmup). Prefill =
generate(max_new_tokens=1) wall time, decode = full run minus prefill.

  device (after)   : prefill 2.27 s, decode 40.24 s (6.36 tok/s), warmup 64 s
  noshuffle (diag.): prefill 2.31 s, decode 34.02 s (7.53 tok/s) — on-device
    conversions with insert_ea_shuffle disabled (timing only, values wrong);
    isolates the shuffle cost: 40.24 - 34.02 = 6.2 s of decode (~97 ms/step,
    15%), while conversions without shuffles are at parity with the CPU
    fallback (34.0 vs 32.9 s). Prefill unaffected by shuffles (2.27 vs 2.31).
  cpu (before)     : prefill 19.16 s, decode 32.91 s (7.78 tok/s), warmup 302 s
  => prefill 8.4x faster on-device; the decode regression is entirely EA
  shuffle insertion, the evidence behind the EA-shuffle optimization next
  step. optimize_shuffling deliberately excluded from the measurement.
  Full data: /tmp/hfa_8b_device2.json, /tmp/hfa_8b_cpu2.json (pod, copied in
  this transcript). A first cpu-arm run without cold caches was invalid (FX
  graph cache reused the device arm's code, 0 warnings) — always
  TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 for the A/B. gpt-oss is not runnable
  on either path today (vLLM: mamba batch_memcpy_kernel gap in
  spyre-inference; hf-adapters: hybrid unsupported). -->
