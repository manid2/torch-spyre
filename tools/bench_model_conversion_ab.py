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
"""Prefill/decode wall time of a vLLM model on Spyre: on-device vs CPU-fallback
FP16<->FP32 conversions (epic #2971 A/B).

The model-level companion of ``tools/bench_dtype_conversion.py``: instead of a
bare conversion, it serves a whole model through vLLM (spyre-inference plugin)
and times prefill and decode, twice:

- ``--arm device`` (after): unmodified torch-spyre; conversions in the model
  graph lower to the on-device DL16TOFP32 / FP32TODL16 ops.
- ``--arm cpu`` (before): ``DtypeOpTable.is_supported`` is patched to reject
  the fp16/bf16 <-> fp32 pairs, so every such conversion in the compiled model
  graph takes the pre-epic ``spyre::to_dtype_cpu`` fallback (device -> CPU ->
  convert -> device).
- ``--arm optimized``: the device arm plus the flag-gated mark-time
  optimizer folded into ``insert_ea_shuffle``, which skips, shares or
  cheapens the EA shuffles that pass would insert (every technique; the
  gate is a single switch). Values stay correct in every arm.

Every arm also counts, per compile, the EA-shuffle marks (what the
unoptimized insertion would shuffle, with source/shape/dtype detail of the
shuffles left, so rewrites can be attributed to model blocks) and the
rewrites the optimizer performs (see ``_instrument_ea_shuffle_passes``);
the totals land in the JSON under ``ea``.

Both arms are separate process invocations (the device is exclusive per
process); run them sequentially, ``device`` first. The engine runs in this
process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``, the uni executor mode
spyre-inference's ``apply_in_process_threading`` exists for), so the patch
reaches the process that compiles and runs the model.

Inductor caches are force-disabled and one compile thread is used: the two
arms trace the same FX graph, so a warm FX graph cache would silently reuse
the other arm's compiled code and bypass the patch entirely (a first cpu-arm
run of the hf-adapters companion bench was invalid for exactly that reason).

Timing protocol, identical for both arms:

- warmup: one ``llm.generate`` over all prompts with ``max_tokens=1``
  (untimed metric, recorded). It runs the real prompt shapes, so lazily
  triggered compiles land here and cannot pollute the timed prefill.
- prefill: one ``llm.generate`` over all prompts with ``max_tokens=1``; its
  wall time is the prefill time, reported as the time to first token (prompt
  processing plus one decode step).
- prefill+decode: one ``llm.generate`` with ``max_tokens=--decode-tokens`` and
  ``ignore_eos=True``; decode wall time is reported as the difference to the
  prefill run (the second call re-prefills the same prompts, so the subtraction
  cancels the prefill share; batch composition is identical across arms, so
  arm-to-arm ratios are exact even where the split is approximate).

Derived metrics recorded per run: ``ttft_s`` (the prefill wall time),
``tpot_s`` (decode wall time over the decode steps per prompt, i.e.
``decode_s / (decode_tokens - 1)``), ``latency_s`` (the full prefill+decode
wall time) and tokens-per-second over decode and over the whole run.

Model construction (weight load, compile, attention warmup) is not timed, but
its wall time is recorded. ``FallbackWarning``s raised during build and
warmup are counted as positive evidence of which conversion path the arm
compiled (cpu arm: conversions fall back; device arm: none).

Usage (on a pod with a Spyre device, dev-env sourced, the venv that has vllm):

    python3 tools/bench_model_conversion_ab.py --arm device --out /tmp/dev.json
    python3 tools/bench_model_conversion_ab.py --arm cpu --out /tmp/cpu.json
    python3 tools/bench_model_conversion_ab.py --arm optimized --out /tmp/opt.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Must be set before vllm (and torch) import. VLLM_PLUGINS registers the
# spyre_inference platform; the in-process engine is what the conversion patch
# needs -- a spawned EngineCore would not carry it.
os.environ.setdefault("VLLM_PLUGINS", "spyre_inference")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
# Cold compiles, same rationale as bench_hfadapters_conversion_ab.py: the two
# arms trace the same FX graph, so a warm FX graph cache would let one arm
# reuse the other arm's compiled code and bypass the conversion patch.
os.environ["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"

_PROMPT_WORDS = (
    "The quick brown fox jumps over the lazy dog while the sun sets quietly "
    "behind the hills and the river keeps flowing toward the distant sea."
)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Model prefill/decode wall time on Spyre with on-device"
        " vs CPU-fallback FP16<->FP32 conversions."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="openai/gpt-oss-20b",
        help="HF model id or path (default: %(default)s)",
    )
    parser.add_argument(
        "--arm",
        choices=("device", "cpu", "optimized"),
        required=True,
        help="device: on-device conversions (after #2971); cpu: conversions"
        " fall back to the host (before); optimized: device arm plus the"
        " optimize_shuffling pass",
    )
    parser.add_argument(
        "--num-prompts", type=int, default=8, help="default: %(default)s"
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=512,
        help="exact prompt length in tokens (default: %(default)s)",
    )
    parser.add_argument(
        "--decode-tokens",
        type=int,
        default=128,
        help="max tokens per prompt in the prefill+decode run (default: %(default)s)",
    )
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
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


def _instrument_ea_shuffle_passes() -> dict[str, Any]:
    """Count, across every compile of this process, the EA-shuffle marks
    ``insert_ea_shuffle`` wants and the rewrites its folded optimizer makes,
    with per-compile detail.

    One wrapper on ``insert_ea_shuffle`` in ``torch_spyre._inductor.passes``
    (the pass list calls it through that module global at call time) sees
    every compile; the optimizer's own accounting
    (``ea_shuffle_optimize.LAST_STATS``/``LAST_REWRITES``) describes the last
    run and is folded in here. Must be installed before the first compile
    builds the pass list, i.e. before the model loads.

    Per compile the instrumentation records the graph's input shapes (to tell
    the prefill, decode and logits graphs apart), the wanted marks, every
    remaining shuffle's source buffer, device size, dtype and element
    arrangement (to attribute rewrites to model blocks by shape), and the
    rewrites the optimizer made (marks skipped, shuffles shared, casts sunk).
    """
    from torch._inductor.dependencies import MemoryDep

    from torch_spyre._inductor import ea_shuffle_optimize as ea_opt
    from torch_spyre._inductor import passes as spyre_passes
    from torch_spyre._C import get_device_size_in_bytes

    stats: dict[str, Any] = {
        "compiles": 0,
        "shuffles_inserted": 0,
        "shuffles_remaining": 0,
        "rewrites_by_technique": {},
        "rewrite_bytes": 0,
        "per_compile": [],
    }

    def _jsonable_ints(values: Any) -> list[Any]:
        """Sizes as plain ints where possible (sympy Integer -> int), else
        strings (symbolic sizes); json.dumps cannot serialize sympy."""
        out = []
        for v in values:
            try:
                out.append(int(v))
            except (TypeError, ValueError):
                out.append(str(v))
        return out

    def _layout_info(op: Any) -> dict[str, Any] | None:
        """Best-effort device-layout summary of a shuffle's output."""
        try:
            from torch_spyre._inductor.ir import FixedTiledLayout

            layout = op.get_layout()
            if not isinstance(layout, FixedTiledLayout):
                return None
            stl = layout.device_layout
            return {
                "ea": str(stl.element_arrangement).split(".")[-1],
                "size": _jsonable_ints(stl.device_size),
                "dtype": str(stl.device_dtype).split(".")[-1],
                "bytes": int(get_device_size_in_bytes(stl)),
            }
        except Exception:
            return None

    def _graph_inputs(graph: Any) -> list[list[Any]]:
        rows = []
        try:
            for name, buf in graph.graph_inputs.items():
                try:
                    rows.append(
                        [name, _jsonable_ints(buf.get_size()), str(buf.get_dtype())]
                    )
                except Exception:
                    rows.append([name, None, None])
        except Exception:
            pass
        return rows

    def _remaining_shuffles(graph: Any) -> list[dict[str, Any]]:
        rows = []
        for op in graph.operations:
            if not getattr(op, "ea_shuffle", False):
                continue
            info = _layout_info(op) or {}
            try:
                reads = [
                    d.name
                    for d in op.get_read_writes().reads
                    if isinstance(d, MemoryDep)
                ]
                info["source"] = reads[0] if reads else None
            except Exception:
                info["source"] = None
            info["name"] = op.get_name()
            rows.append(info)
        return rows

    orig_insert = spyre_passes.insert_ea_shuffle

    def _counting_insert(graph: Any) -> None:
        orig_insert(graph)
        # LAST_STATS/LAST_REWRITES describe only this last compile. Byte
        # counts go through int(): sympy Integers are not JSON serializable.
        record: dict[str, Any] = {
            "inputs": _graph_inputs(graph),
            "shuffles": _remaining_shuffles(graph),
            "wanted": ea_opt.LAST_STATS.get("wanted", 0),
            "inserted": ea_opt.LAST_STATS.get("inserted", 0),
            "rewrites": [{**r, "bytes": int(r["bytes"])} for r in ea_opt.LAST_REWRITES],
            "remaining": ea_opt.LAST_STATS.get("remaining", 0),
        }
        stats["compiles"] += 1
        # "shuffles_inserted" keeps its pre-optimization meaning (what the
        # inserter would have created), so the arms stay comparable: the
        # marks are identical with and without the optimizer.
        stats["shuffles_inserted"] += record["wanted"]
        stats["shuffles_remaining"] += record["remaining"]
        stats["per_compile"].append(record)
        for rewrite in ea_opt.LAST_REWRITES:
            technique = rewrite["technique"]
            stats["rewrites_by_technique"][technique] = (
                stats["rewrites_by_technique"].get(technique, 0) + 1
            )
            stats["rewrite_bytes"] += int(rewrite["bytes"])

    _counting_insert.__name__ = orig_insert.__name__
    _counting_insert.__doc__ = "counting stand-in for insert_ea_shuffle"
    spyre_passes.insert_ea_shuffle = _counting_insert
    return stats


def _set_shuffle_optimization(enabled: bool) -> None:
    """Turn the optimize_shuffling pass on or off for every compile of
    this process.

    Config attributes are set (not env vars) because the config module has
    already been imported; the gate is read at call time by the pass, so
    this reaches vLLM's lazily triggered compiles. Non-optimized arms force
    the pass off so a leaked TORCH_SPYRE_OPTIMIZE_SHUFFLING from the calling
    environment cannot contaminate the baseline. The one gate applies every
    technique.
    """
    from torch_spyre._inductor import config as spyre_config

    spyre_config.optimize_shuffling = enabled
    if not enabled:
        print("pass     : optimize_shuffling OFF (baseline: insert_ea_shuffle only)")
    else:
        print("pass     : optimize_shuffling ON, all techniques")


def _build_prompts(args: argparse.Namespace, tokenizer: Any) -> list[dict[str, Any]]:
    """Deterministic token-id prompts of exactly ``--prompt-tokens`` tokens.

    The prompt repeats ``_PROMPT_WORDS`` enough times that the tokenized text
    is at least the target length, then trims the token ids to exactly that
    length. Exact lengths matter: the sweep labels runs by context length,
    and a word-count approximation overshoots (75 reps of the 27-word
    sentence is 2241 tokens, not 2048 -- enough to exceed max_model_len and
    fail validation). Passing token ids (vLLM's TokensPrompt) keeps the
    tokenizer out of the measurement entirely.
    """
    ids: list[int] = []
    reps = 1
    while len(ids) < args.prompt_tokens:
        ids = tokenizer.encode((_PROMPT_WORDS + " ") * reps)
        reps += 1
    return [{"prompt_token_ids": ids[: args.prompt_tokens]}] * args.num_prompts


def _timed_generate(llm: Any, prompts: list[str], sampling: Any) -> tuple[float, Any]:
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling)
    return time.perf_counter() - t0, outputs


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    import torch

    torch.manual_seed(args.seed)
    if args.arm == "cpu":
        _patch_conversions_to_cpu()
    ea_stats = _instrument_ea_shuffle_passes()
    _set_shuffle_optimization(args.arm == "optimized")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = _build_prompts(args, tokenizer)
    print(f"arm      : {args.arm}")
    print(f"model    : {args.model}")
    print(
        f"prompts  : {args.num_prompts} x {args.prompt_tokens} tokens"
        f" decode run {args.decode_tokens} tokens/prompt"
    )

    # Record every FallbackWarning fired during build and warmup: positive
    # evidence of which path the arm compiled (cpu arm must show conversions
    # falling back; device arm must show none).
    from torch_spyre.ops.fallbacks import FallbackWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        llm = LLM(
            model=args.model,
            tokenizer=args.model,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            # bfloat16, not float16: a quantized checkpoint (e.g. gpt-oss
            # MXFP4) fails upstream's VllmConfig validation in float16. The
            # spyre platform's apply_config_platform_defaults then forces
            # float16 for the actual run, an explicit bfloat16 included.
            dtype="bfloat16",
            seed=args.seed,
        )
        build_s = time.perf_counter() - t0

        # Warmup on the real prompt shapes (untimed): lazily triggered
        # compiles land here, so they cannot pollute the timed prefill.
        t0 = time.perf_counter()
        llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0))
        warmup_s = time.perf_counter() - t0
    fallback_warnings = sum(
        1 for w in caught if issubclass(w.category, FallbackWarning)
    )
    print(f"build    : {build_s:.1f} s (load + compile, untimed metric)")
    print(f"warmup   : {warmup_s:.2f} s (untimed)")
    print(f"fallback : {fallback_warnings} FallbackWarning(s) during build + warmup")

    # Prefill: prompt processing plus one token; at B=1 this is the time to
    # first token.
    prefill_s, _ = _timed_generate(
        llm, prompts, SamplingParams(max_tokens=1, temperature=0.0)
    )
    print(f"prefill  : {prefill_s:.2f} s ({args.num_prompts} prompts)")

    # Prefill + decode; ignore_eos so every prompt decodes the full budget.
    total_s, outputs = _timed_generate(
        llm,
        prompts,
        SamplingParams(max_tokens=args.decode_tokens, temperature=0.0, ignore_eos=True),
    )
    decode_s = total_s - prefill_s
    gen_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    # One decode step per prompt is inside the prefill run, so the decode
    # budget per prompt is decode_tokens - 1 steps (ignore_eos guarantees
    # the full budget ran).
    tpot_s = decode_s / (args.decode_tokens - 1) if args.decode_tokens > 1 else None
    print(
        f"total    : {total_s:.2f} s | decode ~{decode_s:.2f} s"
        f" | {gen_tokens} tokens | {gen_tokens / decode_s:.2f} tok/s decode"
    )
    if tpot_s is not None:
        print(f"ttft/tpot: {prefill_s:.2f} s / {tpot_s * 1000:.0f} ms")
    rewrites = ea_stats["rewrites_by_technique"]
    print(
        f"ea       : {ea_stats['compiles']} compiles,"
        f" {ea_stats['shuffles_inserted']} shuffles wanted,"
        f" {ea_stats['shuffles_remaining']} remaining,"
        f" rewrites {rewrites or '-'}"
    )

    payload = {
        "meta": {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "arm": args.arm,
            "num_prompts": args.num_prompts,
            "prompt_tokens": args.prompt_tokens,
            "decode_tokens": args.decode_tokens,
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "torch_version": torch.__version__,
        },
        "build_s": build_s,
        "warmup_s": warmup_s,
        "fallback_warnings": fallback_warnings,
        "prefill_s": prefill_s,
        "ttft_s": prefill_s,
        "total_s": total_s,
        "latency_s": total_s,
        "decode_s": decode_s,
        "tpot_s": tpot_s,
        "generated_tokens": gen_tokens,
        "decode_tokens_per_s": gen_tokens / decode_s if decode_s > 0 else None,
        "total_tokens_per_s": gen_tokens / total_s if total_s > 0 else None,
        "ea": ea_stats,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"results  : {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
