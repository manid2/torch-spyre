# Proposal 4 — torch-spyre: What It Takes to Make PyTorch Treat Your Accelerator as Just Another Device

**Proposed format:** 30–40 min talk (could be trimmed to 25)
**Track:** PyTorch Ecosystem / Compilers
**Speaker:** Mani Kumar (IBM, torch-spyre)

## Abstract

`torch.randn(4, 16, device="spyre")` looks unremarkable, but behind it sits
torch-spyre: an entirely out-of-tree backend that registers the IBM Spyre AI
accelerator as a first-class PyTorch device via the PrivateUse1 mechanism —
eager kernels, `torch.compile` support through a full Inductor backend,
distributed collectives, and a CI story that keeps it all honest against
upstream PyTorch.

This is an experience-report talk about the parts nobody warns you about:

- **The device registration surface.** Eager dispatch, fake/meta kernels,
  serialization, `torch.Tensor.to` — everything a device needs to stop being
  a second-class citizen, and everything PrivateUse1 does and doesn't give
  you.
- **Living inside Inductor without forking it.** Spyre's constraints are
  unusual — 128-byte sticks, one operator per loop body, hardware-dictated
  element arrangements — and none of them exist in Inductor's vocabulary.
  We show how custom passes (splitting multi-op loop bodies to enable type
  promotion and constants, inserting shuffle kernels for mixed element
  arrangements, tiling solvers including a simulated-annealing layout
  solver) express these constraints out-of-tree, and the one rule that keeps
  such passes from producing silently wrong code.
- **Making real models run.** FP8 `_scaled_mm`, dtype-cast plumbing for
  `torch.sum(t, dtype=...)` and `copy_`, and validating against real
  hf-adapter models rather than synthetic microbenches.
- **Testing as an architecture problem.** How a parameterized op-test
  framework with strict xfails, shard configs that must enumerate every
  test, and CPU-reference comparison on the host keep an out-of-tree backend
  from rotting as upstream PyTorch moves underneath it.

If you are building — or considering building — a PyTorch backend for
non-GPU hardware, this talk is the map of the potholes.

## What attendees will learn

- The full surface area of registering a device with PrivateUse1 and
  supporting `torch.compile` on it, beyond the tutorial examples.
- Patterns for encoding hardware constraints as Inductor passes without
  forking PyTorch, and the failure mode that motivates the "wrap, never
  reconstruct" rule for `inner_fn`.
- How to structure CI and test invariants so an out-of-tree backend tracks
  upstream PyTorch instead of drifting from it.

## Evidence (merged PRs by the speaker)

- [#2236 — LoopLevel IR Multi-ops pass (type promotion & constants)](https://github.com/torch-spyre/torch-spyre/pull/2236)
- [#2286 — FP8 scaled_mm enablement](https://github.com/torch-spyre/torch-spyre/pull/2286)
- [#3158 — Split Reduction ops with to_dtype](https://github.com/torch-spyre/torch-spyre/pull/3158)
- [#1691 — SDSC creation for to_dtype ops](https://github.com/torch-spyre/torch-spyre/pull/1691)
- [#3315 — Propagate layouts for aten.copy with different dtypes](https://github.com/torch-spyre/torch-spyre/pull/3315)
- [#3601 — ElementArrangement in eager mode type conversion](https://github.com/torch-spyre/torch-spyre/pull/3601)
- [#5484 — EA handling in DCI using dimwise_ea fields](https://github.com/torch-spyre/torch-spyre/pull/5484)
- [#5495 — EA Shuffle: enable mixed EA by inserting EA shuffle](https://github.com/torch-spyre/torch-spyre/pull/5495)

Repo: <https://github.com/torch-spyre/torch-spyre>
