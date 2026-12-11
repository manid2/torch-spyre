# Proposal 2 — Un-permuting the DMA: Restoring Element Order in Device–Host Copies on the IBM Spyre Accelerator

**Proposed format:** 20–25 min talk (also works as a poster)
**Track:** Hardware & Runtime / PyTorch Internals
**Speaker:** Mani Kumar (IBM, torch-spyre)

## Abstract

A device-to-host copy should be the most boring operation in a backend: point
the DMA engine at device memory, point it at host memory, go. On the IBM
Spyre accelerator, it isn't.

Spyre organizes memory in 128-byte sticks, and a block of fp32 values
produced on-device may live in those sticks in a permuted arrangement — each
fp32 value split across two fp16 slots, or staggered along a dimension —
because that is the arrangement the producing operator emits. The host, and
PyTorch itself, expect elements in standard order. Copy the raw bytes and
the host silently receives a permuted tensor: shapes and strides look right,
values are scrambled.

This talk is about making the problem disappear inside the copy path. In
torch-spyre, every device–host transfer carries a `DataConversionInfo` (DCI)
— a descriptor handed to the copy engine alongside the DMA that tells it how
to convert while it copies. We extended it with per-dimension element
arrangement facts (`dimwise_ea`) so that:

- A **D2H copy restores**: the engine reads a staggered/permuted device
  layout and writes standard-ordered host memory, including boundary
  handling where the shuffle's padded stick slices map to the valid host
  range.
- An **H2D copy applies**: the same facts, inverted, permute host data into
  the arrangement the device graph expects.
- **Eager mode stays honest**: dtype conversions outside `torch.compile`
  (`.float()`, `.to(dtype)`) update the tensor's element arrangement, so a
  later copy knows what it is restoring rather than guessing.
- **Slices don't lie**: a D2H copy of a slice of an EA-arranged tensor
  describes the arrangement of the whole device tensor; the engine resolves
  the per-slice device offsets instead of applying a descriptor that assumes
  you meant the entire buffer.
- **The fast path stays fast**: dense same-format copies are detected as
  identity conversions and submitted as a plain DMA with no DCI at all.

The result is that `.cpu()`, `.to("spyre")`, and every checkpoint or logging
path in between return correct values on tensors whose device layout PyTorch
has no vocabulary for — with the un-permuting done by the copy engine, not a
host-side fixup kernel.

## What attendees will learn

- Why a raw DMA of an EA-arranged Spyre tensor yields permuted values, and
  what "element arrangement" means at the stick level.
- How to attach layout-conversion metadata to device–host copies so the copy
  engine converts in flight, and when to detect identity copies and skip the
  machinery.
- Why eager-mode type conversions must participate in layout tracking for
  copies to be correct, and how sliced copies complicate the descriptor.

## Evidence (merged PRs)

- [#5484 — EA handling in DCI using dimwise_ea fields](https://github.com/torch-spyre/torch-spyre/pull/5484)
- [#3601 — Add ElementArrangement in eager mode type conversion](https://github.com/torch-spyre/torch-spyre/pull/3601)
