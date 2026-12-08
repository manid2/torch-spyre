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
  ``insert_ea_shuffle`` pass replaced by a name-preserving no-op, so mixed-EA
  ops compile without their shuffle kernels. TIMING ONLY: without the
  shuffles the mixed-EA ops read mismatched element orders, so generated
  values are wrong -- this arm isolates what the inserted shuffles cost at
  runtime, it is not a runnable configuration.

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
        choices=("device", "cpu", "noshuffle"),
        required=True,
        help="device: on-device conversions (after #2971); cpu: conversions"
        " fall back to the host (before); noshuffle: on-device conversions"
        " without EA shuffle insertion (timing diagnostic, values wrong)",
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


def _prepare_env() -> None:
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
    if changes:
        print("env      : " + ", ".join(changes) + " (set before torch import)")


def _disable_ea_shuffle_pass() -> str:
    """Replace ``insert_ea_shuffle`` with a name-preserving no-op.

    Copied from ``tools/frontend_timing/bench_ea_shuffle.py``. Must run before
    the first compile builds the pass list, so before the model loads. Without
    the inserted shuffles, mixed-EA ops read mismatched element orders: the
    generated values are wrong, only the timings are meaningful.
    """
    from torch_spyre._inductor import passes as spyre_passes

    original = spyre_passes.insert_ea_shuffle

    def _disabled_ea_shuffle(graph: Any) -> None:
        return None

    _disabled_ea_shuffle.__name__ = original.__name__
    _disabled_ea_shuffle.__doc__ = "no-op stand-in for insert_ea_shuffle"
    spyre_passes.insert_ea_shuffle = _disabled_ea_shuffle
    return f"{original.__module__}.{original.__name__}"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _prepare_env()
    os.environ.setdefault("HF_HUB_CACHE", "/home/manid2/hub")

    import warnings

    import torch

    torch.manual_seed(args.seed)
    if args.arm == "cpu":
        _patch_conversions_to_cpu()
    if args.arm == "noshuffle":
        disabled = _disable_ea_shuffle_pass()
        print(f"pass     : insert_ea_shuffle DISABLED (no-op in place of {disabled})")
        print(
            "           TIMING DIAGNOSTIC: generated values are wrong without"
            " the shuffles"
        )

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

        def timed_generate(max_new_tokens: int) -> float:
            synchronize()
            t = time.perf_counter()
            model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False)
            synchronize()
            return time.perf_counter() - t

        warmup_s = timed_generate(1)
    fallback_warnings = sum(
        1 for w in caught if issubclass(w.category, FallbackWarning)
    )
    print(f"build    : {build_s:.1f} s (load + compile, untimed metric)")
    print(f"warmup   : {warmup_s:.2f} s (untimed)")
    print(f"fallback : {fallback_warnings} FallbackWarning(s) during load + warmup")

    prefill_s = timed_generate(1)
    print(f"prefill  : {prefill_s:.2f} s ({args.num_prompts} prompts)")

    total_s = timed_generate(args.decode_tokens)
    decode_s = total_s - prefill_s
    gen_tokens = args.num_prompts * args.decode_tokens
    print(
        f"total    : {total_s:.2f} s | decode ~{decode_s:.2f} s"
        f" | {gen_tokens} tokens | {gen_tokens / decode_s:.2f} tok/s decode"
    )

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
        },
        "build_s": build_s,
        "warmup_s": warmup_s,
        "fallback_warnings": fallback_warnings,
        "prefill_s": prefill_s,
        "total_s": total_s,
        "decode_s": decode_s,
        "generated_tokens": gen_tokens,
        "decode_tokens_per_s": gen_tokens / decode_s if decode_s > 0 else None,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"results  : {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
