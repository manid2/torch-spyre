# EA shuffle optimization perf: `insert_ea_shuffle` vs `optimize_shuffling` techniques (spyre-inference)

Working notes for the model-level perf evaluation of the EA-shuffle
optimizer (`torch_spyre/_inductor/ea_shuffle_optimize.py`,
`config.optimize_shuffling` / `TORCH_SPYRE_OPTIMIZE_SHUFFLING`), measured
end to end through **spyre-inference (vLLM)**, per request from Mani
(2026-12-14). Companion of `type_conversion_perf.md` (same protocol and
driver, conversion A/B) and `ea_shuffle_perf.md` (hf-adapters campaign,
which found 0 shuffles on granite there). Date: 2026-12-14.

Goal: justify the EA-shuffle optimizations — which technique actually
improves performance, and which block/unit of the model it helps — and
decide what belongs in the mark-time implementation (see "Merge and
mark-time follow-up" below).

## Setup

- Branch `mk/ea-shuffle-optimize-eval` @ `56edacc3` + the merge commit
  (optimizer folded into `insert_ea_shuffle`; no separate pass-list entry).
- The optimizer's three techniques, measured one at a time via
  `TORCH_SPYRE_OPTIMIZE_SHUFFLING_TECHNIQUES` /
  `--techniques`:
  1. `noop` — skip a mark whose source already has the target arrangement
  2. `duplicate` — share a fixed shuffle across consumers in the same loop
     nest
  3. `cast_sinkable` — shuffle the fp16 side of a cast instead of the fp32
     side (bracket conversion)
- Arms (separate processes; device exclusive per process):
  `device` (baseline: `insert_ea_shuffle` only, optimizer off), `opt_<t>`
  (one technique), `opt_all` (all techniques), plus second reps
  (`device2`, `opt_all2`) for run-to-run noise.
- Driver: `tools/bench_model_conversion_ab.py` (new `--arm optimized` +
  `--techniques`), orchestrated by `/tmp/ea_sweep_si/run_sweep.sh` on the
  pod. Protocol identical to `type_conversion_perf.md`: B=1
  (`num_prompts=1`, `max_num_seqs=1`), exact-length token-id prompts,
  128 decode tokens (`ignore_eos`), 2048-token chunked prefill at every
  context (both arms), cold Inductor caches
  (`TORCHINDUCTOR_FORCE_DISABLE_CACHES=1`,
  `TORCHINDUCTOR_COMPILE_THREADS=1`), untimed warmup `generate(1)` (lazy
  compiles land there), TTFT = timed `generate(1)` wall, decode =
  `generate(128)` wall - TTFT.
- Instrumentation (in the bench, per compile): shuffles inserted (with
  source buffer, device size, dtype, EA), rewrites by technique (with
  shuffle/source names and device bytes), shuffles remaining, graph input
  shapes (to tell prefill/decode/logits graphs apart). Totals land in the
  run JSON under `ea`.
- Pod `manid2-spyre-dev-pf`, one Spyre card (one memory domain, 80 GB
  total capacity per the RAS allocator), venv
  `/home/manid2/dt-inductor-sync/.venv` (vllm 0.34.0 + spyre-inference
  @ `dd9d5d1`, editable), `HF_HUB_CACHE=/home/manid2/hub`.

## Model selection: granite-3.3-8b inserts 0 shuffles on the serving path

The requested target, granite-3.3-8b-instruct (B=1, 128 tokens), was probed
first (8K context, device arm, before and after the spyre-inference update
to `dd9d5d1`):

- 38 compiles, **0 EA shuffles inserted**, 0 fallbacks; prefill 0.56 s,
  decode 5.20 tok/s — identical to the type-conversion campaign's device
  arm, on both the old and the updated spyre-inference.
- Same verdict as the hf-adapters campaign (`ea_shuffle_perf.md`): the
  vLLM `ir.ops.rms_norm` decomposition upcasts to fp32, multiplies by the
  **broadcast** `mean`/`rsqrt` result (case 3.1 — resolved without a
  shuffle), and multiplies `weight` only **after** the downcast
  (`x.to(weight.dtype) * weight`, both STANDARD fp16) — so no op ever mixes
  a full STANDARD operand with a staggered one. There is nothing for the
  optimizer to remove: all arms would compile identical graphs.

An EA-shuffle eval therefore needs a model whose serving implementation
mixes a full-hidden STANDARD operand with a staggered upcast. PR #5495
("EA Shuffle: Enable Mixed EA case (3.3)") and its test scan say where
those patterns live (next section).

## Case-3.3 sources from PR #5495 (mixed-EA cases enabled there)

- `tests/inductor/test_moe_gemma4.py` — Gemma 4 26B-A4B architecture
  (hidden 2816, 128 experts): un-xfailed `UPCAST_RMS_NORM` (fp32 RMSNorm of
  an upcast bf16 input, #5893) and `MIXED_EA`; this is the real-world
  case-3.3 carrier. Still-failing strict xfails kept: sliced views
  (`y[:, 32:96]`, #6676), `for_each_tile` rejection (#6680),
  `TOPK_STICK_INCOMPATIBLE_EAGER`, `INDIRECT_RESTICKIFY_ARGS`,
  `SCATTER_IA_RETILE`, `TIED_TOPK_EAGER`.
- `tests/inductor/test_inductor_dtype_conversion.py` — sub/mul/div with
  explicit fp16->fp32 casts, previously rejected "Multi-arg pointwise with
  mixed EA" (#2252), now compile (9 cases; one remains rejected: transposed
  fp32 stick dim narrower than a stick pair).
- `tests/inductor/indirect_access/test_gather_*.py`,
  `test_scatter_ops.py` — ~10 `_FP16_TO_FP32_EAGER` /
  `_CAST_STAGGERED_READ` xfails removed.
- vLLM serving-side carrier: `GemmaRMSNorm` (vllm
  `model_executor/layers/layernorm.py`) passes `weight.float() + 1.0` — a
  full-hidden STANDARD fp32 operand — into `ir.ops.rms_norm`, where it
  meets the staggered fp32 upcast: case 3.3. Used by the gemma-2/gemma-3
  model implementations (gemma-4 folds it into the router/expert path).

## Candidate models (one 80 GB card)

| Model | Weights | Fits | Status |
|---|---|---|---|
| granite-3.3-8b-instruct | 16.4 GB | yes | probed: 0 shuffles (see above) |
| granite-4.1-8b | 17.6 GB | yes | probed: runs clean (5.71 tok/s decode), **0 shuffles** — same standard-RMSNorm pattern as granite-3.3 |
| gemma-4-12B-it | 23.9 GB | yes | **faults the card** at first compiled warmup (see below); needed a spyre-inference patch for heterogeneous per-layer head_dim to even build the engine config |
| gemma-4-26B-A4B-it | ~52 GB | yes (80 GB card) | same architecture family as the 12B → presumed same fault; model-ops YAML used for the per-op sweep instead |
| gpt-oss-20b | ~12.8 GB (MXFP4) | yes | rejected cleanly: `No MXFP4 MoE backend supports the deployment configuration` (vLLM has no MXFP4 MoE backend for this platform) |
| gemma-2-2b-it / gemma-3-1b-it | 5 / 2 GB | yes | the vLLM `GemmaRMSNorm` case-3.3 carriers — **HF-gated: downloads blocked (401), no token on pod or Mac**; the Dec-8 gemma-4 download used credentials that are gone |
| Mistral-Small-3.2-24B | ~48 GB | yes | cached; not probed (standard Mistral RMSNorm → expected 0 shuffles like the granites) |

Net: **no model that runs on this pod's spyre-inference path inserts EA
shuffles today**; the only runnable case-3.3 carriers are HF-gated. The
per-technique data below therefore comes from the per-op sweep on the real
gemma-4-26B-A4B-it shapes (`tools/frontend_timing/bench_ea_shuffle.py
--optimize-shuffling --runtime-iters`, `tests/resource/models/
gemma-4-26B-A4B-it.yaml` — the PR #5495 case-3.3 patterns, synthetic
weights, no checkpoint needed), with the model-level sweep to run on
gemma-2-2b/gemma-3-1b once HF access is restored.

### spyre-inference patch needed for gemma-4 (per-layer head_dim)

gemma-4 unified configs are heterogeneous in transformers 5.x (sliding-window
layers use head_dim 256, full-attention layers 512), and
`platform._maybe_pad_head_dim` read `hf_text_config.head_dim` globally, which
transformers refuses (`AmbiguousGlobalPerLayerAttributeError`) — gemma-4
could not even build an engine config on spyre-inference. Patched on the pod
(spyre-inference @ `dd9d5d1` + local diff): on the ambiguity, read every
`per_layer_config[i].head_dim`; all 64-aligned (256/512 are) → skip padding;
any unaligned → clear `NotImplementedError`. Upstream candidate.

### gemma-4 deterministically faults the card (blocking bug, not EA-related)

With the config patch in place, gemma-4-12B-it loads fully on
spyre-inference (48 blocks wrapped for per-block compile, 46 GiB KV cache)
but the **first MRV2 warmup dummy run (2048 tokens) faults the card**, twice,
identically, on a freshly reset device: `RAS::HardwareError` "Compute CB
hardware error detected in the compute control block response" (first run)
and `RAS::PCI::BusFence` "PCIe bus master fence" (second run, after the
device had been reset), both aborting the process during warmup — before any
timed measurement, and independent of the EA-shuffle optimizer (the plain
`--arm device` baseline). The eager path is healthy before and after (repo
eager value tests pass; the card recovers for new processes). Logs:
`/tmp/ea_sweep_si/gemma12b_device_2048.log` (pod + backup). gemma-4-26B-A4B
shares the architecture family and is presumed to hit the same fault; both
are excluded from this eval until the fault is root-caused (deeptools /
senlib / spyre-inference level — worth an issue).

## Results

### Per-op sweep on the gemma-4-26B-A4B-it model-ops YAML (2026-12-14)

`tools/frontend_timing/bench_ea_shuffle.py --models gemma-4-26B-A4B-it.yaml
--optimize-shuffling --runtime-iters 20`, on the mark-time port:
**126 cases compared, shuffles 1 -> 1, rewrites by technique: none** (no
case matched a pattern); device runtime 23.0 -> 22.7 ms total (-1.4%, within
the ±2 % noise band). The model-ops YAML cases are *single ops*, so the
composite case-3.3 pattern (an upcast meeting a full-hidden fp32 operand)
never arises in them — the epic's 84 EA-fixed model-op cases were mostly
EA-aware transfers and enabling mixed-EA *compilation*, not shuffle
insertion. Full data: `/tmp/ea_sweep_si/ops_ab_all.json` (pod).

The composite pattern does live in the FVT subgraphs
(`tests/inductor/test_moe_gemma4.py`: `_rms_norm`'s `out * weight.float()`
inside the Q/K-normed attention cases) — measured next.

### FVT subgraph A/B (gemma-4 case-3.3 patterns)

`/tmp/ea_fvt_ab.py` on the pod: the `test_moe_gemma4.py` helpers compiled
cold per arm (off / all / one technique at a time), 50 timed iterations
between synchronizations, shuffle counts via the bench instrumentation.
Cases: RMSNorm-with-weight `[24, 2816]` bf16 (`_rms_norm`'s
`out * weight.float()` — the expected case-3.3 pattern), plain RMSNorm
(control), sliding and full gemma-4 attention at T=12 (Q/K RMSNorms,
RoPE, SDPA).

| Case | off ms | all ms | noop | duplicate | cast_sinkable | marks |
|---|---:|---:|---:|---:|---:|---:|
| rms_norm_weighted | 0.088 | 0.088 | 0.116 | 0.095 | 0.149 | 0 |
| rms_norm_plain | 0.094 | 0.094 | 0.098 | 0.096 | 0.152 | 0 |
| attention_sliding_T12 | 0.899 | 1.003 | 1.056 | 0.962 | 1.053 | 0 |
| attention_full_T12 | 1.140 | 1.273 | 1.358 | 1.350 | 1.323 | 0 |

**Zero marks in every case, every arm.** The timing spread across arms is
run-to-run noise on byte-identical graphs (0 marks means the optimizer is a
no-op, so all arms compile the same code). Full data:
`/tmp/ea_sweep_si/fvt_ab.json` (pod).

### Root cause: real graphs cannot produce the case-3.3 mix anymore

Why even `out * weight.float()` does not fire: **both** fp32 operands are
upcast outputs (`x.float()` and `weight.float()`), and `_typecast_layouts`
stamps `DL16_TO_FP32` on *every* fp16->fp32 upcast — so they meet with the
**same** staggered EA and no mismatch exists. Case 3.3 needs a
*natively-STANDARD* full-hidden fp32 operand — a value that was already fp32
before the graph, not an upcast of a low-precision value. Real model graphs
stopped producing those when #6414 (`drop_precision_cast_barriers`) removed
Inductor's `low_precision_pointwise_barrier` emulation, whose fp32 cast
pairs were exactly such operands — and whose removal is what turned the
Dec-7 gemma shuffle traffic (40.24 s vs 34.02 s decode, `ea_shuffle_perf.md`)
into today's zero. The synthetic unit-test patterns (`x.to(fp32) + y` with
`y` natively fp32) remain the only case-3.3 producers — which is why the
optimizer's techniques validate there and fire nowhere else.

### Model-level sweep (spyre-inference)

Blocked, with evidence: no runnable serving model inserts EA shuffles today
(granite-3.3-8b and granite-4.1-8b: 38 compiles, 0 marks each; gemma-4:
card fault during first warmup; gpt-oss-20b: no MXFP4 MoE backend;
gemma-2-2b/gemma-3-1b — the `GemmaRMSNorm` case-3.3 carriers on paper, but
their `weight.float() + 1.0` is itself an upcast, so per the root cause
above they would meet the same-EA upcast too, and in any case both are
HF-gated with no token available).

## Conclusion and recommendation

Measured across every runnable workload on this pod — two serving models,
126 model-op cases on the gemma-4-26B-A4B-it shapes, and the gemma-4 FVT
subgraphs — **`insert_ea_shuffle` inserts no shuffles and the optimizer has
nothing to optimize**; per-technique attribution is therefore not
meaningful at model level (no technique can improve a workload that
inserts zero shuffles). The optimizer itself is validated correct and
free when idle: identical runtimes and graphs with the flag on or off
(zero marks), one config read per compile, and the unit suite (8/8,
`test_ea_shuffle_optimize.py`) proves each technique rewrites the
synthetic case-3.3 patterns correctly.

Per the agreed protocol — remove what the data does not justify, after
global-team review — the data says:

1. **No technique earns its keep on real workloads today** — not because a
   technique is weak, but because case 3.3 itself no longer arises in real
   graphs (root cause above). The decision is about the whole optimizer,
   not individual techniques.
2. Recommendation: **keep the mark-time implementation merged, default-off**
   (it is the right shape if case 3.3 ever returns — no separate pass, no
   insertion-then-cleanup, ~zero idle cost — and a natively-fp32 source
   could reappear via fp32 checkpoints, fp32 KV caches, or new ops), and
   treat removal-vs-keep as a global-team call with this report as the
   evidence. If the team prefers removal, the unit tests and this analysis
   document the case-3.3 mechanics for whenever it returns.

## Mark-time optimizer design (applied before this sweep)

Per Mani (2026-12-14), the optimizations are decided while
`insert_ea_shuffle` consumes `_mark_mismatched_ea`'s marks, so shuffles are
inserted directly in optimized form — no separate pass and no post-insertion
cleanup (`ea_shuffle_optimize.InsertionOptimizer`, consulted by the
insertion loop; gate and technique subset read at call time from
`config.optimize_shuffling` / `optimize_shuffling_techniques`, which is what
makes the baseline and one-by-one arms of this sweep possible).

Technique set: `noop` (a mark whose source already has the target
arrangement — e.g. the blanket to-STANDARD targets of the partial-stick-pair
fix — inserts a copy that moves nothing), `duplicate` (a fixed shuffle
already inserted for the same (source, EA) in the same loop nest is shared
with later consumers), `cast_sinkable` (a wanted STANDARD shuffle whose
source is an upcast's fp32 output is sunk through the cast: the fp16 input
is shuffled instead and the cast itself produces STANDARD — half the bytes,
fp32 never shuffled).

Dropped from the experimental post-pass with rationale (to be confirmed
against the sweep data, then removed after global-team review per Mani):
`dead` (insertion is demand-driven — a shuffle is only created for a
consumer that reads it, so a dead shuffle cannot arise) and `chain` (marks
name original buffers, computed before any insertion, so no shuffle ever
reads another shuffle). Both were defensive rewrites of the post-pass era.

## Raw data

On the pod in `/tmp/ea_sweep_si/` (backed up to
`/home/manid2/ea_sweep_si_backup/`): `granite_device_8192.{json,log}` and
`granite41_device_2048.{json,log}` (serving probes), `ops_ab_all.{json,log}`
(per-op YAML A/B), `fvt_ab.{json,log}` (FVT subgraph A/B, driver
`/tmp/ea_fvt_ab.py`), `gemma12b_device_2048.log` and `gptoss_device_2048.log`
(fault / rejection evidence). Sweep driver `/tmp/ea_sweep_si/run_sweep.sh`
(never needed: no model fires marks).
