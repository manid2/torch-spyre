# Proposal 3 — From Compile Error to Shuffle Kernel: Enabling Mixed Element Arrangements in Model Graphs

**Proposed format:** 25–30 min talk (also works as a poster)
**Track:** Compilers / Hardware & Performance
**Speaker:** Mani Kumar (IBM, torch-spyre)

## Abstract

The IBM Spyre accelerator stores tensors in 128-byte sticks, and a block of
fp32 values may occupy those sticks in either of two element arrangements
(EA): standard, one value per slot, or staggered, values permuted across
stick pairs. Which arrangement a tensor has is dictated by the hardware
operator that produced it — a device-side dtype cast emits staggered output,
and some operators only accept one arrangement. For a long time, any
`torch.compile` graph in which an operator saw operands of mixed
arrangements was a hard compile-time rejection: the layout propagation pass
threw rather than guess.

This talk presents how we turned that class of errors into working code with
a single new compiler pass in torch-spyre, our out-of-tree Inductor backend:

- **`insert_ea_shuffle`** runs after layout finalization and restickify
  insertion. For every operator that produces a standard-arrangement output
  while consuming a staggered operand with a non-broadcast stick, it inserts
  a `shuffle` — materialized as an `aten::clone` of the operand, committed
  to the input layout, that rearranges elements from staggered to standard.
- **Layout propagation learns an `_operand_ea` rule** that resolves the
  arrangement from full-stick candidates, so degenerate cases like size-1
  sticks resolve correctly instead of crashing the solver.
- **Codegen emits the `shuffle` Spyre op** whenever an operator's inputs
  disagree on arrangement within the allowed set, covering pointwise,
  reduction, and topk operators.
- **Hardware edges become explicit rejections, not silent corruption**: odd
  stick counts work because shuffle codegen counts sticks from the padded
  device size, while widths that cannot form whole stick pairs are rejected
  with a named reason rather than producing garbage.
- **Real models, not just microbenches**: a Gemma unit test exercises mixed
  EA shuffle cases end to end, and the xfails it retired are the
  before/after evidence.

We close with the boundary of the pass — sliced staggered tensors are the
tracked follow-up — and with registering `aten::_to_copy` so eager and
compiled dtype casts agree on arrangement, keeping the two paths from
diverging.

## What attendees will learn

- How to model a hardware-dictated layout property (element arrangement) in
  Inductor's layout propagation without forking PyTorch.
- The anatomy of an automatic fix-up pass: detect the unsupported mix,
  insert a converting clone, commit its layout, and emit the device op.
- How to graduate "unsupported" into "supported" one operator class at a
  time, with real-model validation and strict test expectations as the
  safety net.

## Evidence (merged PRs)

- [#5495 — EA Shuffle: enable mixed EA by inserting EA shuffle](https://github.com/torch-spyre/torch-spyre/pull/5495)
  (supersedes the removed `spyre::stagger_to_standard_ea` custom op)
