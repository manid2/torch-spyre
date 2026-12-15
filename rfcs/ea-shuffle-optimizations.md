# RFC: EA Shuffle Optimizations

| | |
|---|---|
| Status | Draft (eval branch `mk/ea-shuffle-optimize-eval` @ `48a26bab`) |
| Date | 2026-12-15 |
| Area | Compiler — element arrangement (EA) |
| Related | PR torch-spyre#5495 (mixed EA case 3.3, `insert_ea_shuffle`), issue #5673, [RFC 2971 FP32 Element Arrangement](https://github.com/torch-spyre/rfcs/blob/main/2971-FP32ElementArrangement/2971-FP32ElementArrangementRFC.md) |
| Data | `rfcs/data/hf-transformers-mixed-ea-scan.json` (scan output), `rfcs/data/scan_hf_transformers.py` (scanner) |

## 1. Summary

`insert_ea_shuffle` (PR #5495) makes mixed-EA graphs runnable: when
an op's operands mix a full staggered tensor with a full STANDARD tensor
(case 3.3 of `_resolve_pointwise_ea`), the pass inserts an `aten::clone`
shuffle that re-arranges the staggered operand to STANDARD. Each shuffle is
an extra device copy on a hot path, so this RFC proposes deciding the
optimizations while the insertion runs: a shuffle that would be redundant,
shareable, or cheaper in another shape is never inserted in unoptimized
form.

The decisions are: `noop` (skip a mark whose source already has the target
arrangement), `duplicate` (share one fixed shuffle across consumers in a loop
nest), and a **minimum-count path selection** that enumerates the ways a
consumer can receive the source — the direct insertion or a flip of a cast in
the source's producing chain (`cast_sinkable`, `downcast_sink`,
`bracket_cancel`) — and picks the cheapest. One switch gates all of them:
`TORCH_SPYRE_OPTIMIZE_SHUFFLING`.

## 2. Background

Element arrangement (EA) is a Spyre hardware property of a layout: the order
of elements inside a 128-byte stick. `DtypeOpTable.ea_map` stamps the
arrangement of every fp16↔fp32 conversion (RFC 2971):

| Conversion | Input EA | Output EA |
|---|---|---|
| fp16/bf16 → fp32 (upcast) | STANDARD | `DL16_TO_FP32` (staggered) |
| fp16/bf16 → fp32 (upcast) | `FP32_TO_DL16` | STANDARD (round trip) |
| fp32 → fp16/bf16 (downcast) | STANDARD | `FP32_TO_DL16` (staggered) |
| fp32 → fp16/bf16 (downcast) | `DL16_TO_FP32` | STANDARD (round trip) |

`_resolve_pointwise_ea` (propagate_layouts.py) then classifies every
multi-arg pointwise op:

- **case 3.1** — the STANDARD operand can broadcast (size-1 on the stick
  axis, e.g. an RMSNorm `mean`): output stays staggered, no shuffle. This is
  how the common `x.float() * rsqrt(mean + eps)` resolves.
- **case 3.2** — the staggered operand can broadcast: STANDARD output, no
  shuffle.
- **case 3.3** — a full STANDARD operand and a full staggered operand
  coexist: output STANDARD; `insert_ea_shuffle` inserts a shuffle clone for
  each staggered operand.
- **case 2b** — staggered operands only (no STANDARD): staggered output, no
  shuffle.

A shuffle is an `aten::clone` built from the staggered buffer in the
committed input layout; at runtime it is a full-device-size copy per
consumer per loop trip. The EA shuffle insertion is optimized when its count is minimal.

## 3. Context: where the mixed-EA patterns live

### 3.1 Source scan (transformers)

Case 3.3 needs, in one pointwise op: a **staggered operand** (the fp32
output of an upcast of a full-hidden *activation*), and a **full-hidden
STANDARD fp32 operand** derived from a *parameter* (`weight.float()`,
`1.0 + weight.float()`) that the serving stack materializes without an
in-graph conversion. The scan (`rfcs/data/scan_hf_transformers.py`) applies
that signature as regexes over all `modeling_*.py` files of
`huggingface/transformers` @ `cb7c779c` (5.28.0.dev0, 2026-12-14; 577 model
directories; 229 with any upcast pattern).

Strong-pattern families — the case-3.3 source carriers, and the exploration
list for the next phase:

| Family (transformers) | Norm pattern | Representative checkpoints (downloads/month) |
|---|---|---|
| `gemma`, `gemma2`, `gemma3`, `gemma4`, `gemma4_unified`, `gemma3n`, `recurrent_gemma`, `t5gemma`, `t5gemma2`, `diffusion_gemma`, `embedding_gemma2`, `vaultgemma` | `output * (1.0 + self.weight.float())` or `normed * self.weight.float()` | gemma-4-31B-it (5.1M), gemma-4-12B-it (1.4M), gemma-3-4b-it (905k), gemma-2-2b-it (258k) |
| `qwen3_next`, `qwen3_5`, `qwen3_5_moe`, `qwen4`, `qwen4_exp`, `qwen4_moe` | `output * (1.0 + self.weight.float())` | Qwen4-35B-A3B (291k), Qwen3.8-Flash-Next (411k), Qwen3-Next-80B-A3B (121k) |
| `step3p7` | `output * (1.0 + self.weight.float())` | Step-3.7-Flash (15k) |
| `minimax_m3_vl` | gemma-style scale | MiniMax-M3 family (395k) |
| `muse_glimmer`, `muse_spark` | `normed_output * self.weight.float()` | Muse-Glimmer-30B (160k), Muse-Spark-Open-816B-A42B (219k) |
| `neomme` | `normed_output * self.weight.float()` | — |
| `moshi`, `kyutai_speech_to_text` | norm weight float + fp32 rope | moshiko-pytorch-bf16 (290k) |

Non-carriers: the llama/granite/mistral-style RMSNorm
(`self.weight * hidden_states.to(input_dtype)` — scale applied after the
downcast, both operands fp16) has no fp32 mixing point; its only fp32 op
mixes the upcast with the *broadcast* mean (case 3.1).

### 3.2 Serving-stack dependence: case 2b vs case 3.3

The scan finds the *source* pattern; the case number depends on how the
fp32 operand reaches the compiled graph:

- **hf-adapters**: parameters are graph inputs, so `weight.float()` stays an
  in-graph conversion and comes out staggered. The norm multiply then has
  two staggered operands → **case 2b, no shuffle**.
- **vLLM/spyre-inference**: `GemmaRMSNorm` passes `weight.float() + 1.0` —
  a full-hidden STANDARD fp32 operand — into `ir.ops.rms_norm`, where it
  meets the staggered activation upcast → **case 3.3**.
- **FVT subgraphs / model-ops YAML**: weights are passed in fp32 (or
  pre-upcast), so `.float()` is a no-op and the operand is STANDARD →
  **case 3.3** (`tests/inductor/test_moe_gemma4.py` `MIXED_EA`,
  `UPCAST_RMS_NORM` cases).

## 4. First mark then optimize & insert EA shuffle

`torch_spyre/_inductor/ea_shuffle_optimize.py` — the optimization decisions
run *inside* `insert_ea_shuffle` while it consumes `_mark_mismatched_ea`'s
marks, so shuffles are inserted directly in optimized form. No separate
pass, no post-insertion cleanup. Gated by a single switch,
`config.optimize_shuffling` (`TORCH_SPYRE_OPTIMIZE_SHUFFLING`, default
off, read at call time), that applies every technique.

At a mixed op, a staggered operand can be *received* in STANDARD form by
more than one route: produced plus an inserted shuffle, through a flipped
conversion (the bracket makes the cast itself land STANDARD), or via a
shuffle another consumer already triggered. The insertion loop walks these
EA paths per mark — the `[EA-SHUFFLE]` SELECT / SKIP / INSERT / SUMMARY
logging records the chain and the chosen path — and the optimizer selects
the path with the fewest inserted shuffles:

```mermaid
---
title: insert_ea_shuffle decision path (case 3.3)
---
flowchart TD
    OP["Multi-arg pointwise op"] --> RES["_resolve_pointwise_ea"]
    RES -->|"all STANDARD"| C1["case 1 — no shuffle"]
    RES -->|"staggered only"| C2B["case 2b — no shuffle"]
    RES -->|"STANDARD can broadcast<br/>(e.g. RMSNorm mean)"| C31["case 3.1 — no shuffle"]
    RES -->|"staggered can broadcast"| C32["case 3.2 — no shuffle"]
    RES -->|"full STANDARD × full staggered"| C33["case 3.3 — mark operands"]
    C33 --> GATE{"optimize_shuffling<br/>enabled?"}
    GATE -->|"off"| INS["Insert shuffle clone<br/>(baseline arm)"]
    GATE -->|"on"| T1{"noop?<br/>source already has target EA"}
    T1 -->|"yes"| DROP["Skip insertion —<br/>consumer reads source"]
    T1 -->|"no"| T2{"duplicate?<br/>same (source, EA) already<br/>shuffled in this loop nest"}
    T2 -->|"yes"| SHARE["Share the existing shuffle"]
    T2 -->|"no"| MIN{"min-count selection:<br/>direct insertion vs<br/>every chain flip"}
    MIN -->|"direct cheapest<br/>(ties prefer it)"| INS
    MIN -->|"flip the cast producing<br/>the marked source"| SINK["cast_sinkable (upcast: shuffle the<br/>narrow fp16 side) / downcast_sink<br/>(one fp32-side shuffle serves<br/>all consumers of the cast)"]
    MIN -->|"flip a cast further up<br/>the chain"| BRACKET["bracket_cancel — one entry<br/>shuffle lands the round-trip<br/>exit where consumers want it"]
    classDef noshuffle fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef mark fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef decide fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef outcome fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class C1,C2B,C31,C32 noshuffle
    class C33 mark
    class GATE,T1,T2,MIN decide
    class INS,SHARE,SINK,BRACKET outcome
    class DROP noshuffle
```

Techniques, each tried before a shuffle is inserted:

- **`noop`** — a mark whose source already has the target arrangement
  inserts a copy that moves nothing; the consumer reads the source directly.
- **`duplicate`** — a fixed (whole-operand) shuffle already inserted for the
  same `(source, EA)` in the same loop nest is shared with later consumers
  instead of shuffled again per consumer. A loop-carried/tiled shuffle is
  never shared.
- **`min_count_assignment`** — every other mark is resolved by enumerating
  the candidate receive paths and picking the cheapest by
  `(shuffle count, loop-carried shuffles, bytes)`; ties prefer the direct
  path, which rewrites nothing. A looped consumer's own shuffle is
  loop-carried (one copy per trip), so a single fixed flip beats it even at
  wider element width — and a flip is only valid when every reader of every
  buffer it would re-lay out is the chain's next cast or a marked consumer
  whose target matches, so a locally cheap flip that would strand a
  downstream reader is rejected. The flip options:
  - **`cast_sinkable`** — flip the upcast producing the marked source:
    shuffle its fp16 input in the arrangement for which the cast itself
    yields STANDARD. Half the bytes, fp32 never shuffled.
  - **`downcast_sink`** — flip the downcast: shuffle its fp32 input to
    `DL16_TO_FP32` so the downcast yields STANDARD. Equal count for one
    consumer but wider; it wins when several consumers read the downcast's
    output and the one flip serves them all.
  - **`bracket_cancel`** — flip a cast further up the chain. A round trip
    `x.float()…type_as(x)` lands back in whichever fp16 arrangement its
    entry had, so one narrow entry shuffle lands the exit in the arrangement
    its consumers want — zero shuffles at the exit.

Size-1 sticks need no technique: layout propagation already resolves a mix
whose operand is size-1 on the stick axis through its sparse-stick
candidate (cases 3.1/3.2), so such operands never reach a mark.

## 5. Measured: gemma-4-26B-A4B-it end-to-end token compare (hf-adapters)

### 5.1 Test environment

| Item | Value |
|---|---|
| Pod | `manid2-spyre-dev-pf` (one Spyre card, one memory domain, 80 GB), model cache `HF_HUB_CACHE=/home/manid2/hub` |
| torch-spyre, main arm | `main` @ `1de99849` |
| torch-spyre, optimized arm | `mk/ea-shuffle-optimize-eval` @ `48a26bab` (+ `TORCH_SPYRE_OPTIMIZE_SHUFFLING=1`) |
| hf-adapters | `cf43106`, repo `/home/manid2/dt-inductor/hf-adapters` |
| transformers | 5.26.0 |
| Python / venv | 3.12.16, `uv run --active` (activates `~/dt-inductor/.venv`); non-interactive shells must source **all** of `~/.bashrc.d/*.sh` (`dev-env.sh` + `torch-spyre-local.sh`) |
| Harness | `tests/spyre/test_e2e_token_compare_spyre.py`, suite `token_compare` |

Command (both arms, run from `/home/manid2/dt-inductor/hf-adapters`; the
optimized arm adds `TORCH_SPYRE_OPTIMIZE_SHUFFLING=1`):

```bash
TORCH_LOGS="+torch_spyre.inductor" \
TORCH_LOGS_FORMAT=short \
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 \
uv run --active --no-sync pytest -vvv -s \
--suite token_compare tests/spyre/test_e2e_token_compare_spyre.py  \
--model-path "google/gemma-4-26B-A4B-it" &>/tmp/perf-ea-shuffle-<arm>.txt
```

### 5.2 Inputs

| Input | Value |
|---|---|
| Model | `google/gemma-4-26B-A4B-it` (registry `gemma4_moe`, adapter `hf_gemma4_moe.py`) |
| dtype | bfloat16 |
| Prompt | `"The capital of France is"` |
| Generation | prefill + 4 greedy decode steps, batch 1 |
| Reference | stock HF forward on CPU (same input ids) |

### 5.3 Results

| Arm | torch-spyre | Outcome | EA decisions (all SKIP) | Shuffles | Rewrites |
|---|---|---|---|---|---|
| main | `1de99849` | 1 passed, 342.15 s | 330: 253 `no_mixed_ea`, 71 `all_broadcast`, 6 `topk_already_STANDARD` | 0 | — |
| optimized, all techniques | `48a26bab` | 1 passed, 341.22 s | 330 (identical) | 0 | 0 (0 marks) |

Correctness (both arms): **top-1 agreement 5/5 steps** — prefill +
decode-1..4 greedy tokens `The / capital / of / France / is` match the HF
CPU reference; max logit diff 0.8125, mean ≤ 0.222, no NaNs on either side.
759 (main) / 766 (optimized) sdsc ops compiled; wall times differ by 0.9 s
(within noise, as expected with the optimizer idle).

**Reading:** 0 case-3.3 marks, on both arms — the adapter's default norm
path applies the scale *after* the downcast (`normed.to(dtype) * weight`,
both operands bf16), and even the `weight_in_fp32=True` variant of
`gemma4_rms_norm` keeps `weight.float()` in-graph, where a parameter upcast
comes out staggered (case 2b). The optimizer is idle by construction; this
run is an end-to-end correctness check of the branch with the gate on, not
a perf A/B.

## 6. Next steps

1. **Patch the hf-adapter to force case 3.3.** `hf_gemma4_moe.py` has no
   mixed-EA logic today — all nine `gemma4_rms_norm` call sites default
   `weight_in_fp32=False` (only `hf_embeddinggemma2.py` uses the fp32 path).
   The patch: upcast the RMSNorm weights to fp32 and take the
   `weight_in_fp32=True` path, so `weight.float()` is a no-op and the
   operand arrives as a full-hidden STANDARD fp32 graph input — recreating
   the vLLM `GemmaRMSNorm` situation (§3.2). Constraint: the upcast must
   happen *after* the device move — `prepare_for_spyre` runs before the
   blanket `model.to(dtype, device)` in `_move_to_spyre_with_layout`
   (hf_common.py), so an upcast there is downcast again; do it lazily on
   first forward (before the first compile) or exclude the norm weights
   from the blanket cast.
2. **Re-run the §5 two-arm compare with shuffles present** and collect
   shuffle counts, optimizer rewrites, and runtimes for both arms. A
   `bracket_cancel` (depth-2 flip) carrier test is also still needed:
   consecutive casts fuse into one conversion buffer, so unit graphs rarely
   materialize a two-cast chain.
3. **Extend to the other carrier families** (§3.1): gemma-4-31B-it /
   gemma-4-12B-it and the gemma-2/3 checkpoints, Qwen3-Next / Qwen4,
   Step-3.7, MiniMax-M3-VL, Muse-Glimmer/Spark, NeoMM, moshi,
   embeddinggemma — plus granite-4.1-8b via spyre-inference (a real case-3.3
   stack today).
