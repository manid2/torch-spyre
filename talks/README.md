# Talk Proposals — PyTorchCon Europe 2027

Conference: PyTorchCon Europe 2027, Amsterdam, 8–9 April 2027.
CFP: <https://email.linuxfoundation.org/submit-to-speak-register-pytorchcon-europe-2027>
(separate poster CFP linked from the same page).

## Proposals

| # | File | Topic | Primary PRs |
|---|------|-------|-------------|
| 1 | [01-multi-op-loop-splitting.md](01-multi-op-loop-splitting.md) | Splitting multi-op loop bodies in LoopLevel IR to enable type promotion & constants — **primary pick** | [#2236](https://github.com/torch-spyre/torch-spyre/pull/2236), [#3158](https://github.com/torch-spyre/torch-spyre/pull/3158), [#1691](https://github.com/torch-spyre/torch-spyre/pull/1691), [#3315](https://github.com/torch-spyre/torch-spyre/pull/3315) |
| 2 | [02-device-host-ea-restore.md](02-device-host-ea-restore.md) | Restoring permuted elements in device–host copies via `dimwise_ea` in the DataConversionInfo | [#5484](https://github.com/torch-spyre/torch-spyre/pull/5484), [#3601](https://github.com/torch-spyre/torch-spyre/pull/3601) |
| 3 | [03-ea-shuffle-mixed-graphs.md](03-ea-shuffle-mixed-graphs.md) | Enabling mixed EA cases in model graphs by inserting the `shuffle` Spyre op | [#5495](https://github.com/torch-spyre/torch-spyre/pull/5495) |
| 4 | [04-fp8-scaled-mm.md](04-fp8-scaled-mm.md) | Enabling FP8 `_scaled_mm` on an out-of-tree accelerator backend | [#2286](https://github.com/torch-spyre/torch-spyre/pull/2286) |
| 5 | [05-out-of-tree-backend.md](05-out-of-tree-backend.md) | Umbrella experience report: building torch-spyre on PrivateUse1 | all of the above |

## Notes for submission

- The CFP email is composed of linked images; session format, talk length, and
  abstract word limits were not visible in the email body. **Confirm the exact
  requirements on the CFP page before submitting** and trim each abstract to
  the stated limit — they are currently ~200–300 words, which fits most
  PyTorch-community CFP forms.
- Proposal 1 is the strongest technical story (a compiler pass with a clear
  problem/solution arc and user-visible payoff). Proposal 5 is the broadest
  audience fit. Proposals 2, 3, and 4 also work as posters.
- Proposals 2 and 3 split the Element Arrangement work along its natural seam:
  2 is the runtime/copy-engine story (device–host transfers restore element
  order in flight), 3 is the compiler story (an Inductor pass that inserts
  shuffle ops so mixed-EA graphs compile). They share only the EA concept and
  can be submitted independently.
- All proposals reference merged, publicly linked PRs in
  [torch-spyre/torch-spyre](https://github.com/torch-spyre/torch-spyre).
