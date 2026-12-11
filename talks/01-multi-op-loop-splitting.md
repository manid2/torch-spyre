# Proposal 1 — When Your Accelerator Can't Fuse: Splitting Multi-Op Loop Bodies in torch.compile

**Proposed format:** 25–30 min talk
**Track:** Compilers / PyTorch Internals
**Speaker:** Mani Kumar (IBM, torch-spyre)

## Abstract

Every compiler talk is about fusion. This one is about the opposite.

`torch.compile`'s Inductor backend fuses pointwise operations into a single
loop body over tiles of memory — a great strategy for GPUs, and a disaster
for hardware that can only execute one operator per loop body. On the IBM
Spyre accelerator, a fused loop body containing two ops is not slower, it is
unrepresentable: the device programming model maps one computed buffer to one
device-side operation. The result was that perfectly ordinary PyTorch failed
to compile. Implicit type promotion was the worst offender:

```python
x = torch.randn(4, 16, dtype=torch.float32, device="spyre")
y = torch.randn(4, 16, dtype=torch.float16, device="spyre")
torch.add(x, y)  # y is implicitly promoted — and un-compilable
```

Dynamo traces the promotion as a `to_dtype` node, Inductor fuses it into the
`add`'s loop body, and the Spyre backend has to reject the graph. The same
happened for constants: `torch.add(x, 1.0)` materializes the scalar as a
buffer inside a multi-op loop body.

This talk presents the LoopLevel IR multi-ops pass we built in torch-spyre,
an out-of-tree PyTorch backend for the Spyre accelerator. The pass detects
loop bodies containing multiple operators and splits them into individual
computed buffers, one per device operation, while preserving Inductor's
symbolic index expressions. We show why naively rebuilding those expressions
produces silently wrong code, how the `WrapperHandler` interception pattern
avoids it, and how the pass grew to cover reduction ops with explicit dtype
(`torch.sum(t, dtype=torch.float32)`), dtype-changing copies (`aten.copy_`),
and SDSC creation for standalone `to_dtype` casts.

Attendees will leave with a practical recipe for writing Inductor IR passes
in an out-of-tree backend — and an appreciation for hardware where the
interesting compiler problem is splitting, not fusing.

## Why the device can't fuse (the technical core)

- **The unit of device work is one named operation template.** Spyre compiles each
  operator to an SDSC descriptor naming exactly one *opfunc* (`add`, `matmul`,
  `clip`, `DL16TOFP32`) with its iteration space, work division across the 32
  cores, tensor layouts, and compile-time constants. A fused loop body containing
  two ops matches no opfunc — the device has no representation of it. "Fusion" on
  Spyre is expressed as *sequencing* separate `sdsc_execute` ops with intermediate
  buffers between them, which is precisely what the split produces.
- **Static dataflow, not a register machine.** Spyre is a decoupled access-execute
  architecture (AGEN units sequence data movement, COMP units define per-op
  compute streams). Each opfunc is a dataflow template with its own operand
  placement — matmul parks weights in the 64 KB XRF, conv holds outputs in PE
  LRF. An intermediate between two opfuncs is a real tensor in memory with a
  physical layout, not a register value, so two ops cannot share one program
  body the way GPU threads chain ops through registers.
- **Per-op stick-layout constraints conflict.** Matmul outputs require the stick
  on the generated dimension; reductions require the reduction dimension in the
  stick; broadcast/unary ops require identical stick layouts across all tensors.
  A body mixing a dtype cast with arithmetic would have to satisfy both ops'
  layout requirements at once — the pipeline instead inserts restickify ops
  *between* ops.
- **Precision transitions are themselves device ops.** An fp16→fp32 cast is the
  `DL16TOFP32` opfunc, whose output may be staggered (a mixed element arrangement
  the consumer cannot read directly), and precision changes the elements per
  stick (64 at 16-bit, 128 at FP8) — so even the loop's addressing differs across
  the cast.
- **Constants must be compile-time, not buffers.** OpFunc scalars travel as
  compile-time `constants` (clamp's `clipMin`/`clipMax`, layernormscale's `eps`),
  never as 1-d tensor buffers, so the `1.0` in `torch.add(x, 1.0)` must be
  materialized as a device buffer by the split rather than fused away.
- **The split must run early.** Everything downstream of LoopLevel IR — layout
  propagation, work division, scratchpad planning, OpSpec creation — assumes one
  op per buffer, so the pass runs before layout propagation, where the fused
  bodies are first visible.
- **And it loses nothing.** Because intermediates live in the LX scratchpad or
  the HBM pool rather than registers, splitting does not forfeit the
  register-resident intermediate that GPU fusion exists to win.

## What attendees will learn

- How Dynamo/Inductor represent type promotion, constants, and dtype casts in
  the graph, and where they end up in fused loop bodies.
- How to implement a custom IR pass in an out-of-tree backend that mutates
  Inductor's `ComputedBuffer` codegen safely (wrap `inner_fn`, never
  reconstruct symbolic index expressions — and why).
- How "one op per loop body" hardware constraints invert the usual
  fusion-driven compiler design, and how to reconcile the two models.

## Outline

1. The Spyre accelerator in 5 minutes: sticks, one computed buffer per
   device op, and why fused loop bodies are unrepresentable (not just slow).
2. Where multi-op loop bodies come from: type promotion, constants, explicit
   `dtype=` arguments, and dtype-changing `copy_`.
3. The split_multi_ops pass: detection, splitting, and the `WrapperHandler`
   pattern for safe `inner_fn` interception.
4. The bug that motivated the safety rule: stale symbolic index expressions
   and silent wrong code.
5. Extensions: reductions with `to_dtype`, `aten.copy_` propagation, SDSC
   creation for standalone casts.
6. Results: previously-failing user code that now compiles and runs on
   `device="spyre"` unmodified.

## Evidence (merged PRs)

- [#2236 — LoopLevel IR Multi-ops pass (type promotion & constants)](https://github.com/torch-spyre/torch-spyre/pull/2236)
- [#3158 — Split Reduction ops with to_dtype](https://github.com/torch-spyre/torch-spyre/pull/3158)
- [#1691 — Add SDSC creation for to_dtype ops](https://github.com/torch-spyre/torch-spyre/pull/1691)
- [#3315 — Propagate layouts for aten.copy with different dtypes](https://github.com/torch-spyre/torch-spyre/pull/3315)
