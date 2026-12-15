# Proposal 3 — FP8 Quantized Matmuls on an Out-of-Tree Accelerator: Enabling `_scaled_mm` for IBM Spyre

**Proposed format:** 20–25 min talk (also works as a poster)
**Track:** Performance / Quantization
**Speaker:** Mani Kumar (IBM, torch-spyre)

## Abstract

FP8 quantization is table stakes for modern LLM inference, and PyTorch's
entry point for it is deceptively small: `torch.ops.aten._scaled_mm`, a
single operator taking scale factors for both operands. Enabling it on a new
accelerator, however, touches every layer of the stack at once — and none of
the pieces can be built in isolation.

This talk is a case study of enabling `_scaled_mm` on the IBM Spyre
accelerator through torch-spyre, an out-of-tree PyTorch backend that
registers Spyre as a first-class `device="spyre"` via PrivateUse1. We follow
the operator down the stack:

- **Operator semantics:** what `_scaled_mm` promises about scales,
  accumulation dtype, and output, and which of those promises map onto
  Spyre's fixed-point-friendly dataflow.
- **Layout prerequisites:** FP8 operands arrive with stick-alignment and
  tiling requirements that the tensor-layout propagation layer had to learn
  first — matmul layouts on Spyre are 2-D blocking decisions, not simple
  row-major strides.
- **Codegen:** fixing SDSC (the device-side dataflow description) generation
  so the backend compiler emits a correct FP8 matmul, including the story of
  two earlier attempts that got stuck and what unblocked them.
- **Validation:** checking numerics against a reference implementation when
  the device has no kernel for the check itself — comparisons must happen on
  the host, and tolerances must be justified against an fp32 reference.

The takeaway is a checklist for anyone wiring a quantized matmul onto new
hardware through PyTorch: the operator is one PR, but the layout system, the
codegen, and the numerical harness each get a vote.

## What attendees will learn

- What `aten._scaled_mm` requires from a backend, beyond the signature.
- How stick-aligned, tiled layouts constrain FP8 matmul on non-GPU hardware
  and how to propagate those layouts through Inductor out-of-tree.
- How to validate quantized numerics on a device that cannot run the
  comparison itself.

## Evidence (merged PRs)

- [#2286 — FP8 scaled_mm enablement](https://github.com/torch-spyre/torch-spyre/pull/2286)
  (building on layout prerequisites in [#2401](https://github.com/torch-spyre/torch-spyre/pull/2401)
  and prior attempts [#2477](https://github.com/torch-spyre/torch-spyre/pull/2477),
  [#2077](https://github.com/torch-spyre/torch-spyre/pull/2077))
