# EA shuffle benchmarking — status (2026-12-08)

Working notes for benchmarking the EA shuffle op (case 3.3 mixed-EA insertion,
`insert_ea_shuffle`) in the hf-adapters serving path, and measuring
`optimize_shuffling` technique-by-technique. Branch:
`mk/ea-shuffle-optimize-eval` @ `dca330cc` (+ local changes, uncommitted).
Companion of `epic_2971_exit_message.md`.

## What was built

Per-technique gating, benchmark arm, and instrumentation (local changes,
synced to the pod, lint-clean, tests green):

| File | Change |
|---|---|
| `torch_spyre/_inductor/config.py` | new `optimize_shuffling_techniques` (env `TORCH_SPYRE_OPTIMIZE_SHUFFLING_TECHNIQUES`), read at call time |
| `torch_spyre/_inductor/ea_shuffle_optimize.py` | `TECHNIQUES` + `_enabled_techniques()`; dead/noop/chain gated individually inside `_try_drop_shuffle`; `duplicate` and `cast_sinkable` gated in the main loop |
| `tools/bench_hfadapters_conversion_ab.py` | new `--arm optimized` + `--techniques T1,T2`; instrumentation counts (across all compiles) shuffles inserted, rewrites by technique, shuffled device bytes, shuffles remaining |
| `tests/inductor/test_ea_shuffle_optimize.py` | new `test_technique_gating_leaves_excluded_rewrites_alone` |

Pod run recipe (tmux, per `AGENTS.local.md`): `source ~/.bashrc.d/dev-env.sh`,
`cd /home/manid2/dt-inductor/torch-spyre`, interpreter
`/home/manid2/dt-inductor-git/.venv/bin/python3` (has `transformers` +
`hf_adapters`; its `torch_spyre` resolves to the synced tree).
`test_ea_shuffle_optimize.py`: **8/8 passed** on the pod. 2b smoke run of the
new arm: mechanics OK (12 compiles, all fields in JSON) — but note the 2b
inserts 0 shuffles.

## Models and inputs

### Models

| Model | Role | Architecture | Checkpoint dtype | Serving dtype on Spyre |
|---|---|---|---|---|
| `ibm-granite/granite-3.3-8b-instruct` | all sweep arms (cpu/device/noshuffle/optimized*) | granite: hidden 4096, 40 layers, 32 attn / 8 KV heads, vocab 49159 | bf16 | `torch.bfloat16` (via `dtype_for_model_path`) |
| `ibm-granite/granite-3.3-2b-instruct` | smoke test of the new `optimized` arm only | granite: hidden 2048, 40 layers | bf16 | bf16 |

Both served through the hf-adapters public entry point
(`AutoSpyreModelForCausalLM.from_pretrained` + `.generate`, greedy,
`do_sample=False`), the same path as the Dec 7 epic #2971 measurements. The
hidden size (4096 / 2048) is a multiple of 64, so the fp16 stick dim is fully
aligned; the mixed-EA pattern, where it occurs, comes from the RMSNorm-style
`.float()` upcasts inside the compiled blocks (fp32 upcast output is
DL16_TO_FP32-staggered; 4096 fp32 = 128 sticks of 32).

### Inputs (identical in every arm; arms are separate processes)

- **Prompts:** 4 identical copies of a fixed 27-word sentence repeated 18×
  (`bench_hfadapters_conversion_ab.py`'s `_PROMPT_WORDS`), ≈512 tokens each
  after `encode_prompts` tokenization → prefill batch 4 × ~512 tokens.
- **Decode:** `max_new_tokens=64` per prompt → 256 generated tokens total.
- **Timing protocol:** warmup `generate(1)` (untimed); prefill = wall time of
  `generate(1)`; decode = wall time of `generate(64)` minus prefill; each
  timed call between `torch_spyre.streams.synchronize` calls.
- **Seed:** 0 (`torch.manual_seed`; generation is greedy so the seed only
  affects weights/inputs, not decoding).
- **Env:** `TORCHINDUCTOR_FORCE_DISABLE_CACHES=1`,
  `TORCHINDUCTOR_COMPILE_THREADS=1` (cold compiles, in-process pass
  instrumentation visible), `HF_HUB_CACHE=/home/manid2/hub`.

Derived activation shapes inside the compiled blocks: prefill
`[4, ~512, 4096]` bf16, decode steps `[4, 1, 4096]`; the fp32 upcast regions
double the element width (32 elems/stick).

### Other inputs in this work

- **EA-histogram probe** (`/tmp/ea_probe.py`): 8b model, one `"hello world"`
  prompt, 2 generated tokens — enough to trigger the lazily-compiled decode
  graphs (model load alone compiles nothing).
- **Unit tests** (`tests/inductor/test_ea_shuffle_optimize.py`): synthetic
  `(4, 128)` fp16/fp32 device tensors — the minimal case-3.3 pattern
  (`x.to(fp32) + y` etc.); these still insert 1 shuffle on the current tree,
  proving the insertion machinery works.

## Sweep results so far (granite-3.3-8b-instruct, 4×512-token prompts, 64 decode steps, back-to-back same session)

| arm | prefill s | decode s | tok/s | shuffles inserted | rewrites |
|---|---:|---:|---:|---:|---:|
| cpu (baseline) | 17.72 | 35.26 | 7.26 | 0 | — |
| device (shuffles inserted) | 2.32 | 33.38 | 7.67 | **0** | — |
| noshuffle (diagnostic) | 2.22 | 35.05 | 7.30 | — | — |
| optimized (all techniques) | 2.20 | 35.10 | 7.29 | **0** | 0 |

Sweep stopped after `opt_all`; the remaining single-technique arms were
pointless (see finding below). JSONs on pod in `/tmp/ea_shuffle_bench/`.

## Pivotal finding: the current branch inserts NO EA shuffles for this model

- Counter verified working: the instrumentation wrapper runs on every compile
  (12 compiles counted), `graph.operations` is a flat `OpsView` while the
  wrapper runs (loop-nested shuffles would be seen), and the unit test
  confirms `insert_ea_shuffle` still inserts shuffles for a synthetic mixed-EA
  case on this same tree.
- Runtime agrees: `device` ≈ `noshuffle` within noise (33.4 vs 35.1 s decode,
  ordering flipped vs Dec 7), i.e. no shuffle kernels to pay for.
- `opt_all` performed 0 rewrites (nothing to optimize).

### vs. the Dec 7 measurement (epic #2971 exit message)

Dec 7 (pod tree @ `13d483b0`): device decode 40.24 s, noshuffle 34.02 s →
"6.2 s shuffle insertion cost". That comparison was **across runs 13 h apart
on a different tree**. Today's back-to-back runs on `dca330cc` show no shuffle
cost at all.

`13d483b0` is a sibling (not ancestor) of our `983c3b9c` — same EA-pass
change, different base. `git diff 13d483b0 dca330cc -- torch_spyre/` = 17
commits, 31 files. EA-relevant candidates in that window:

- `55b4eb23` — `drop_precision_cast_barriers` pass (removes Inductor's
  `low_precision_pointwise_barrier` marks; without the pass, those marks make
  the lowering wrap low-precision pointwise nodes in fp32 cast pairs, which
  create the fp32 intermediates that mix EAs).
- `spyre.copy` retile branch in `_single_arg_op_layout` (propagate_layouts).
- WSR/loop-tiling changes (74 lines in `loop_tiling_lowering.py`).

hf-adapters on the pod is unchanged since Dec 7 (only an op-test YAML fix),
and the model cache is the same.

## Input shapes that trigger case 3.3 (from propagate_layouts.py)

Whether the mixed-EA shuffle fires is **shape-dependent**; the conditions
read out of `torch_spyre/_inductor/propagate_layouts.py`:

1. **The stagger must be stamped on the conversion output.**
   `_typecast_layouts` (propagate_layouts.py:784-793) stamps
   `DtypeOpTable.ea_map(fp16, fp32, STANDARD) = DL16_TO_FP32` on an upcast,
   but falls back to STANDARD when the stick variable's range is 1 — the
   **stick dim (hidden/last dim) must have extent > 1**. Per
   element_arrangement.md, a `DL16_TO_FP32` layout must also span whole
   stick pairs along the stick dim (≥ 64 elements at fp16) to survive
   `insert_staggered_ea_padding`; a stick dim narrower than 64 is rejected.
2. **The STANDARD operand at the mixing op must be full, not broadcast.**
   `_resolve_pointwise_ea` cases 3.1/3.2 resolve the mix without a shuffle
   whenever the opposite-EA operand *can broadcast* — the test is a sparse
   stick (`stride_map[-1] == 0`, i.e. the operand is size-1 on the hidden
   axis). A reduction over the stick dim (an RMSNorm **mean**) is exactly
   such a broadcast operand → case 3.1, no shuffle. A **per-channel
   full-hidden operand** (e.g. Gemma's `(1 + weight)` scale) is full →
   case 3.3, shuffle inserted.
3. **Batch/seq are non-stick dims**: a decode step's seq=1 does not change
   the classification; the hidden size is what matters (it is the stick dim).

This explains granite-3.3-8b: hidden 4096 (stick-aligned), staggered upcast
buffers exist, but its RMSNorm mixes the upcast with the *mean* (broadcast on
hidden) → case 3.1 everywhere → 0 shuffles, correct values. Gemma 4's norm
multiplies by a full-hidden `(1 + weight)` — the case-3.3 pattern the epic
validated on ("Gemma 4 + hf-adapters e2e").

Consequence for benchmarking: probes and sweeps must feed **bench-identical
input shapes** (4 × ~512-token prompts + decode steps), not toy prompts —
`/tmp/ea_probe3.py` does exactly that (the earlier probes used "hello world",
which is fine for the EA histogram but could in principle miss patterns;
probe3 reuses the bench's `_PROMPT_WORDS` construction and `encode_prompts`).

## In flight — PAUSED 2026-12-08 (Mani reconnecting; resume from here)

- Downloads DONE on the pod: `google/gemma-4-12B-it` (23.9 GB, single
  `model.safetensors`, multimodal) and
  `mistralai/Mistral-Small-3.2-24B-Instruct-2506` (fp32 shards, 90 GB; loads
  as bf16). tmux `ea-dl` cleaned up.
- `/tmp/ea_probe3.py` (bench-shaped mixed-EA probe) was launched on
  gemma-4-12B in pod tmux `ea-probe3`, log `/tmp/ea_probe3.log` — it runs
  unattended; read its `TOTAL:` line on resume (grep "CASE 3.3" for the
  per-op mixed conditions).
- Resume plan: if probe3 shows case-3.3 ops on gemma → full 9-arm sweep on
  gemma-4-12B (reuse `/tmp/ea_sweep.sh` with `MODEL=google/gemma-4-12B-it`,
  `OUT=/tmp/ea_shuffle_bench_gemma`); then the same for mistral. If gemma
  shows 0 mixed ops too → fall back to `bench_ea_shuffle.py
  --optimize-shuffling --runtime-iters` (per-op cases from the model YAMLs,
  incl. gemma-4-26B-A4B-it) with `TORCH_SPYRE_OPTIMIZE_SHUFFLING_TECHNIQUES`
  for per-technique runs.

## Granite verdict (probes 1 + 2): shuffles legitimately absent — no bug

`/tmp/ea_probe.py` + `/tmp/ea_probe2.py` on the pod:

- Staggered buffers **do** exist: 18 `DL16_TO_FP32` outputs / 24 reads across
  the 12 compiles (compiles 5/6/10/11 — the RMSNorm `.float()` upcasts).
- But **zero ops mix a full STANDARD operand with a full staggered operand**
  (the case-3.3 condition `_mark_mismatched_ea` shuffles for): 6 ops have
  staggered operands, none mixed. Greedy output text is sane.
- Model load alone compiles nothing — the 12 compiles are triggered by the
  first `generate` calls (lazy per-shape compiles).

So on `dca330cc`, granite-3.3-8b needs no EA shuffles and computes correct
values. The Dec 7 "6.2 s shuffle insertion cost" measured the old tree
(`13d483b0`): without `55b4eb23`'s `drop_precision_cast_barriers`, Inductor's
precision-cast emulation wraps low-precision pointwise nodes in fp32 cast
pairs — extra staggered intermediates that mix with STANDARD operands and
trigger case 3.3 shuffles. Our branch drops those marks, so the pattern (and
its cost) is gone. That closes the epic's "EA shuffle perf" open item for
granite: **the shuffle cost was eliminated as a side effect of #6414, not by
the optimizer.**

## Model plan (per Mani, 2026-12-08): granite, gemma4, mistral

| # | Model | Status |
|---|---|---|
| 1 | `ibm-granite/granite-3.3-8b-instruct` (bf16) | sweep done — 0 shuffles, see above |
| 2 | `google/gemma-4-12B-it` (bf16) | downloading; mixed-EA probe first, then sweep if case 3.3 fires |
| 3 | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` (bf16) | downloading; same protocol |

(12B gemma4 chosen over the epic's 26B-A4B: same `gemma4_unified`
architecture, less than half the weights; both are in
`tests/resource/models/`. If bench wall-time on the 24B mistral is a problem,
`mistralai/Ministral-3-14B-Instruct-2512` — also in the epic's model list —
is the fallback.)

## Next steps

1. Probe gemma-4-12B for case-3.3 ops; if mixed ops exist, run the full sweep
   there (cpu/device/noshuffle/opt_all + one technique at a time) — that is
   where `optimize_shuffling` has something to optimize.
2. Same for mistral.
3. Optional (for the docs narrative): `git worktree` at `13d483b0` on the
   pod, back-to-back device/noshuffle there, to directly attribute the Dec 7
   6.2 s to the precision-cast-emulation cast pairs.
4. Write methodology + results into
   `docs/source/compiler/element_arrangement.md`.
