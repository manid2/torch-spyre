#!/usr/bin/env python3
# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Model prefill/decode wall time via hf-adapters: on-device vs CPU-fallback
FP16<->FP32 conversions (epic #2971 A/B).

The model-level companion of ``tools/bench_dtype_conversion.py``: it serves a
whole HuggingFace model on Spyre through the hf-adapters public entry point
(``AutoSpyreModelForCausalLM`` + ``generate``, the path whose ``patch_rmsnorm``
adapter was retired because torch-spyre now lowers the stock fp32-upcast
RMSNorm on device) and times prefill and decode, twice:

- ``--arm device`` (after): unmodified torch-spyre; the fp32 upcasts inside
  the compiled blocks lower to the on-device DL16TOFP32 / FP32TODL16 ops.
- ``--arm cpu`` (before): ``DtypeOpTable.is_supported`` is patched to reject
  the fp16/bf16 <-> fp32 pairs, so every such conversion in the compiled model
  takes the pre-epic ``spyre::to_dtype_cpu`` fallback (device -> CPU ->
  convert -> device).
- ``--arm noshuffle`` (diagnostic): on-device conversions with the
  ``insert_ea_shuffle`` pass replaced by a name-preserving no-op and
  ``optimize_shuffling`` forced off. TIMING ONLY: without the shuffles the
  mixed-EA operands (case 3.3 of ``_resolve_pointwise_ea``) read mismatched
  element orders, so the generated values are wrong -- this arm isolates
  what the inserted shuffles cost at runtime, it is not a runnable
  configuration. ``insert_staggered_ea_padding`` stays on: it only pads
  input shapes for staggered layouts and carries no EA-mixing semantics.
  Every arm records its generated token ids, so the arms' outputs can be
  compared after the fact (the correct arms should agree; noshuffle is
  expected to differ).
- ``--arm optimized``: the device arm plus the flag-gated
  ``optimize_shuffling`` pass, which removes, merges or cheapens the shuffles
  ``insert_ea_shuffle`` inserted. ``--techniques dead,noop,...`` restricts it
  to a subset of its rewrites (one at a time, to attribute the benefit);
  without the flag all techniques run. Values stay correct in every
  configuration of this arm.

Every arm except ``noshuffle`` also counts, across the process's compiles,
the shuffles ``insert_ea_shuffle`` inserts; the ``optimized`` arm additionally
reports the rewrites ``optimize_shuffling`` performed (per technique, with the
shuffled device bytes) and the shuffles it left in place.

The measurement scopes type conversions to the fp16/bf16 <-> fp32 pairs only
(the pairs the cpu-arm patch rejects); integer and bool conversions, where
they appear in a graph, stay on device in every arm and are not part of the
comparison.

The arms are separate process invocations (the device is exclusive per
process); run ``device`` first. The patch is installed before the model loads,
so it covers every compile -- hf-adapters compiles its blocks at load time.
Inductor caches are force-disabled and one compile thread is used: the FX graph
is identical in both arms, so a warm FX graph cache would silently reuse the
other arm's compiled code and bypass the patch entirely (seen in a first run:
the cpu arm compiled nothing and logged no fallback).

Timing protocol, identical for both arms, each timed call between
``torch_spyre.streams.synchronize`` calls:

- warmup: one ``generate(max_new_tokens=1)`` (untimed metric, recorded).
- prefill: one ``generate(max_new_tokens=1)``; wall time is the prefill time
  (prompt processing plus one decode step).
- prefill+decode: one ``generate(max_new_tokens=--decode-tokens)``; decode wall
  time is reported as the difference to the prefill run (the second call
  re-prefills the same prompts, so the subtraction cancels the prefill share;
  the batch is identical across arms, so arm-to-arm ratios are exact even
  where the split is approximate).

Usage (on a pod with a Spyre device, dev-env sourced, and a venv that has both
torch_spyre and the hf-adapters checkout importable):

    python3 tools/bench_hfadapters_conversion_ab.py --arm device --out /tmp/dev.json
    python3 tools/bench_hfadapters_conversion_ab.py --arm cpu --out /tmp/cpu.json
    python3 tools/bench_hfadapters_conversion_ab.py --arm optimized \\
        --techniques dead --out /tmp/opt-dead.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PROMPT_WORDS = (
    "The quick brown fox jumps over the lazy dog while the sun sets quietly "
    "behind the hills and the river keeps flowing toward the distant sea."
)

#: Techniques ``--arm optimized --techniques`` accepts. Keep in sync with
#: TECHNIQUES in torch_spyre/_inductor/ea_shuffle_optimize.py (not imported
#: here: argument parsing runs before torch is imported).
_TECHNIQUES = ("dead", "noop", "chain", "duplicate", "cast_sinkable")


def _parse_techniques(value: str) -> list[str]:
    names = [t.strip() for t in value.split(",") if t.strip()]
    unknown = [t for t in names if t not in _TECHNIQUES]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown technique(s) {unknown}; choose from {list(_TECHNIQUES)}"
        )
    return names


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Model prefill/decode wall time via hf-adapters on Spyre"
        " with on-device vs CPU-fallback FP16<->FP32 conversions."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ibm-granite/granite-3.3-8b-instruct",
        help="HF model id or path (default: %(default)s)",
    )
    parser.add_argument(
        "--arm",
        choices=("device", "cpu", "noshuffle", "optimized"),
        required=True,
        help="device: on-device conversions (after #2971); cpu: conversions"
        " fall back to the host (before); noshuffle: on-device conversions"
        " without EA shuffle insertion (timing diagnostic, values wrong);"
        " optimized: device arm plus the optimize_shuffling pass",
    )
    parser.add_argument(
        "--techniques",
        type=_parse_techniques,
        default=None,
        help="comma-separated subset of the optimizer's rewrites to enable"
        f" with --arm optimized (one of {list(_TECHNIQUES)}; default: all)",
        metavar="T1,T2",
    )
    parser.add_argument(
        "--num-prompts", type=int, default=4, help="default: %(default)s"
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=512,
        help="approximate prompt length in tokens (default: %(default)s)",
    )
    parser.add_argument(
        "--decode-tokens",
        type=int,
        default=64,
        help="max_new_tokens in the prefill+decode run (default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="JSON results file")
    return parser.parse_args(argv)


def _patch_conversions_to_cpu() -> None:
    """Reject the fp16/bf16 <-> fp32 pairs, sending those conversions to the
    CPU fallback branch of the to_dtype lowering (the pre-epic path)."""
    import torch
    from torch_spyre._inductor.dtype_ops import DtypeOpTable

    pairs = {
        (torch.float16, torch.float32),
        (torch.float32, torch.float16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
    }
    original = DtypeOpTable.is_supported.__func__

    def _patched(cls: Any, src_dtype: Any, dst_dtype: Any) -> bool:
        if (src_dtype, dst_dtype) in pairs:
            return False
        return original(cls, src_dtype, dst_dtype)

    DtypeOpTable.is_supported = classmethod(_patched)
    print(
        "patch    : DtypeOpTable.is_supported rejects fp16/bf16 <-> fp32"
        " (conversions fall back to CPU)"
    )


def _prepare_env(args: argparse.Namespace) -> None:
    """Normalize import-time-read env vars. Must run before any torch import."""
    changes = []

    def set_var(name: str, value: str) -> None:
        if os.environ.get(name) != value:
            os.environ[name] = value
            changes.append(f"{name}={value}")

    # Cold compiles: the two arms trace the same FX graph, so a warm FX graph
    # cache would reuse the other arm's compiled code and bypass the patch.
    set_var("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")
    set_var("TORCHINDUCTOR_COMPILE_THREADS", "1")
    if args.arm == "noshuffle":
        # Belt and braces (the default is off): the diagnostic arm must not
        # run the optimizer either.
        set_var("TORCH_SPYRE_OPTIMIZE_SHUFFLING", "0")
    if changes:
        print("env      : " + ", ".join(changes) + " (set before torch import)")


def _disable_ea_passes() -> list[str]:
    """Replace ``insert_ea_shuffle`` with a name-preserving no-op.

    The mechanism is ``tools/frontend_timing/bench_ea_shuffle.py
    --disable-pass``: ``CustomPreSchedulingPasses`` builds its pass list from
    these module globals when the first compile instantiates it, so swapping
    them before the model loads keeps every other number comparable. Without
    the inserted shuffles, mixed-EA ops read mismatched element orders: the
    generated values are wrong, only the timings are meaningful.

    ``insert_staggered_ea_padding`` is deliberately NOT disabled: it only
    pads input shapes for staggered layouts and has no EA-mixing semantics.
    """
    from torch_spyre._inductor import passes as spyre_passes

    disabled = []
    for name in ("insert_ea_shuffle",):
        original = getattr(spyre_passes, name)

        def _noop(graph: Any, _original=original) -> None:
            return None

        _noop.__name__ = original.__name__
        _noop.__doc__ = f"no-op stand-in for {name}"
        setattr(spyre_passes, name, _noop)
        disabled.append(f"{original.__module__}.{original.__name__}")
    return disabled


def _instrument_ea_shuffle_passes() -> dict[str, Any]:
    """Count, across every compile of this process, the shuffles
    ``insert_ea_shuffle`` inserts and the rewrites ``optimize_shuffling``
    performs.

    Both counters wrap the pass functions in
    ``torch_spyre._inductor.passes``'s namespace -- the pass list calls them
    through those module globals at call time, the same rebinding
    ``_disable_ea_passes`` relies on. ``optimize_shuffling`` only runs
    when ``config.optimize_shuffling`` is on, so its counters stay None in an
    arm that leaves it off.

    Must run before the first compile builds the pass list, so before the
    model loads.
    """
    from torch_spyre._inductor import ea_shuffle_optimize as ea_opt
    from torch_spyre._inductor import passes as spyre_passes

    stats: dict[str, Any] = {
        "compiles": 0,
        "shuffles_inserted": 0,
        "shuffles_remaining": None,
        "rewrites_by_technique": {},
        "rewrite_bytes": 0,
    }

    orig_insert = spyre_passes.insert_ea_shuffle

    def _counting_insert(graph: Any) -> None:
        orig_insert(graph)
        stats["compiles"] += 1
        stats["shuffles_inserted"] += sum(
            1 for op in graph.operations if getattr(op, "ea_shuffle", False)
        )

    _counting_insert.__name__ = orig_insert.__name__
    _counting_insert.__doc__ = "counting stand-in for insert_ea_shuffle"
    spyre_passes.insert_ea_shuffle = _counting_insert

    orig_opt = spyre_passes.optimize_shuffling

    def _counting_opt(graph: Any) -> None:
        orig_opt(graph)
        # LAST_REWRITES/LAST_REMAINING describe only this last compile, so
        # they are folded into the totals here after every call.
        stats["shuffles_remaining"] = (stats["shuffles_remaining"] or 0) + (
            ea_opt.LAST_REMAINING
        )
        for rewrite in ea_opt.LAST_REWRITES:
            technique = rewrite["technique"]
            stats["rewrites_by_technique"][technique] = (
                stats["rewrites_by_technique"].get(technique, 0) + 1
            )
            stats["rewrite_bytes"] += rewrite["bytes"]

    _counting_opt.__name__ = orig_opt.__name__
    _counting_opt.__doc__ = "counting stand-in for optimize_shuffling"
    spyre_passes.optimize_shuffling = _counting_opt
    return stats


def _enable_shuffle_optimization(techniques: list[str] | None) -> None:
    """Turn on the optimize_shuffling pass for every compile of this process.

    Config attributes are set (not env vars) because the config module has
    already been imported; both are read at call time by the pass gate, so
    this works for hf-adapters' load-time compiles.
    """
    from torch_spyre._inductor import config as spyre_config

    spyre_config.optimize_shuffling = True
    if techniques is not None:
        spyre_config.optimize_shuffling_techniques = list(techniques)
        print(f"pass     : optimize_shuffling ON, techniques={techniques}")
    else:
        print("pass     : optimize_shuffling ON, all techniques")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _prepare_env(args)
    os.environ.setdefault("HF_HUB_CACHE", "/home/manid2/hub")

    import warnings

    import torch

    torch.manual_seed(args.seed)
    if args.arm == "cpu":
        _patch_conversions_to_cpu()
    stats: dict[str, Any] | None = None
    if args.arm == "noshuffle":
        for disabled in _disable_ea_passes():
            print(f"pass     : {disabled} DISABLED (no-op in place)")
        print(
            "           optimize_shuffling forced off; TIMING DIAGNOSTIC:"
            " generated values are wrong without the shuffles"
        )
    else:
        stats = _instrument_ea_shuffle_passes()
        if args.arm == "optimized":
            _enable_shuffle_optimization(args.techniques)

    from hf_adapters import AutoSpyreModelForCausalLM, encode_prompts
    from hf_adapters.auto_spyre_model import dtype_for_model_path
    from torch_spyre.ops.fallbacks import FallbackWarning
    from torch_spyre.streams import synchronize
    from transformers import AutoTokenizer

    reps = max(1, args.prompt_tokens // len(_PROMPT_WORDS.split()))
    prompts = [(_PROMPT_WORDS + " ") * reps] * args.num_prompts
    print(f"arm      : {args.arm}")
    print(f"model    : {args.model}")
    print(
        f"prompts  : {args.num_prompts} x ~{args.prompt_tokens} tokens,"
        f" decode run {args.decode_tokens} tokens/prompt"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    encoded = encode_prompts(tokenizer, prompts)
    dtype = dtype_for_model_path(args.model, target_device="spyre")

    # Record every FallbackWarning fired during load and warmup: positive
    # evidence of which path the arm compiled (cpu arm must show conversions
    # falling back; device arm must show none).
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        model = AutoSpyreModelForCausalLM.from_pretrained(args.model, dtype=dtype)
        build_s = time.perf_counter() - t0

        def timed_generate(max_new_tokens: int) -> tuple[float, Any]:
            synchronize()
            t = time.perf_counter()
            sequences = model.generate(
                **encoded, max_new_tokens=max_new_tokens, do_sample=False
            )
            synchronize()
            return time.perf_counter() - t, sequences

        warmup_s, _ = timed_generate(1)
    fallback_warnings = sum(
        1 for w in caught if issubclass(w.category, FallbackWarning)
    )
    print(f"build    : {build_s:.1f} s (load + compile, untimed metric)")
    print(f"warmup   : {warmup_s:.2f} s (untimed)")
    print(f"fallback : {fallback_warnings} FallbackWarning(s) during load + warmup")

    prefill_s, _ = timed_generate(1)
    print(f"prefill  : {prefill_s:.2f} s ({args.num_prompts} prompts)")

    total_s, sequences = timed_generate(args.decode_tokens)
    decode_s = total_s - prefill_s
    # Generated tokens only (drop the prompt prefix), for cross-arm
    # comparison: the correct arms should agree, noshuffle is expected to
    # differ. Greedy decoding; SEN169-vs-IEEE rounding can still flip a token
    # between the device and cpu arms, so compare as "mostly equal", not
    # exact.
    in_width = encoded["input_ids"].shape[1]
    gen_token_ids = sequences[:, in_width:].tolist()
    gen_tokens = args.num_prompts * args.decode_tokens
    print(
        f"total    : {total_s:.2f} s | decode ~{decode_s:.2f} s"
        f" | {gen_tokens} tokens | {gen_tokens / decode_s:.2f} tok/s decode"
    )
    if stats is not None:
        rewrites = sum(stats["rewrites_by_technique"].values())
        line = (
            f"shuffles : {stats['shuffles_inserted']} inserted across"
            f" {stats['compiles']} compiles"
        )
        if args.arm == "optimized":
            line += (
                f", {stats['shuffles_remaining']} remaining after {rewrites}"
                f" rewrite(s) {stats['rewrites_by_technique']}"
                f" ({stats['rewrite_bytes']} device bytes shuffled by removed ops)"
            )
        print(line)

    payload = {
        "meta": {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "arm": args.arm,
            "num_prompts": args.num_prompts,
            "prompt_tokens": args.prompt_tokens,
            "decode_tokens": args.decode_tokens,
            "dtype": str(dtype),
            "torch_version": torch.__version__,
            "techniques": args.techniques,
        },
        "build_s": build_s,
        "warmup_s": warmup_s,
        "fallback_warnings": fallback_warnings,
        "prefill_s": prefill_s,
        "total_s": total_s,
        "decode_s": decode_s,
        "generated_tokens": gen_tokens,
        "decode_tokens_per_s": gen_tokens / decode_s if decode_s > 0 else None,
        "generated_token_ids": gen_token_ids,
        "compiles": stats["compiles"] if stats else None,
        "shuffles_inserted": stats["shuffles_inserted"] if stats else None,
        "shuffles_remaining": stats["shuffles_remaining"] if stats else None,
        "rewrites_by_technique": stats["rewrites_by_technique"] if stats else None,
        "rewrite_bytes": stats["rewrite_bytes"] if stats else None,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"results  : {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
