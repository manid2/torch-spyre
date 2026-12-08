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
"""Measure FP16 <-> FP32 conversion wall time on Spyre: on-device vs CPU fallback.

Epic #2971 moved dtype conversions onto the device: before, a compiled
``x.to(torch.float32)`` fell back to the host (``spyre::to_dtype_cpu``, a
device -> CPU -> convert -> device round trip); after, it lowers to the
on-device DL16TOFP32 / FP32TODL16 ops (``torch_spyre/_inductor/dtype_ops.py``).

This script compiles a bare conversion both ways and reports the wall-clock
time of running it, so the two arms differ only in where the conversion runs:

- ``device`` (after): the lowering finds the pair in ``DtypeOpTable`` and
  emits the on-device conversion op.
- ``cpu`` (before): ``DtypeOpTable.is_supported`` is patched to return False
  for the pair under test only, so the lowering takes the same
  ``eager_fallback(to_dtype_cpu)`` branch the pre-epic code took.

Both arms compile in this one process, interleaved per case, with cold
Inductor caches and a Dynamo reset between arms. Timing follows
``tools/frontend_timing/bench_ea_shuffle.py --runtime-iters``: each timed
iteration runs between ``torch_spyre.streams.synchronize`` calls, so async
launch time is excluded. Min and median over the iterations are reported,
plus the speedup ``cpu_min / device_min``.

Each case also checks the converted values against a CPU reference, so a
silently broken compile cannot pass as a fast one.

Usage (on a pod with a Spyre device; nothing here runs without one):

    python3 tools/bench_dtype_conversion.py
    python3 tools/bench_dtype_conversion.py --shapes 2048x4096 --iters 50
    python3 tools/bench_dtype_conversion.py --directions fp16_to_fp32

``--shapes`` takes ``ROWSxCOLS`` (or ``ROWSxCOLSx...``) tensor shapes. The
defaults span decode-row to prefill-activation sizes at a 4096 hidden size,
all multiples of the 64-element fp16 stick.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

_HERE = Path(__file__).resolve().parent.parent
DEFAULT_SHAPES = ("1x4096", "128x4096", "2048x4096", "4096x4096")
DIRECTION_NAMES = ("fp16_to_fp32", "fp32_to_fp16")
WARMUP_ITERS = 5
# The value check compares a device conversion against the CPU conversion of
# the same tensor. fp16 -> fp32 is exact; fp32 -> fp16 rounds, and Spyre's
# fp16 format (SEN169) may pick a neighboring value than IEEE fp16 does, so
# allow the fp16 unit roundoff.
ALLCLOSE_RTOL = 1e-3
ALLCLOSE_ATOL = 1e-3


@dataclass
class ArmResult:
    """One arm's timing of one case."""

    arm: str  # "device" (after) or "cpu" (before)
    iters: int
    min_ms: float
    median_ms: float
    mean_ms: float
    max_ms: float


@dataclass
class CaseResult:
    """One (direction, shape) case, both arms."""

    direction: str
    shape: tuple[int, ...]
    numel: int
    status: str = "ok"
    error: str | None = None
    device: ArmResult | None = None
    cpu: ArmResult | None = None

    @property
    def speedup(self) -> float | None:
        if self.device is None or self.cpu is None:
            return None
        if self.device.min_ms <= 0:
            return None
        return self.cpu.min_ms / self.device.min_ms


def _prepare_env() -> None:
    """Normalize import-time-read env vars. Must run before any torch import."""
    changes = []

    def set_var(name: str, value: str) -> None:
        if os.environ.get(name) != value:
            os.environ[name] = value
            changes.append(f"{name}={value}")

    def drop_var(name: str) -> None:
        if name in os.environ:
            del os.environ[name]
            changes.append(f"{name} unset")

    # Cold compiles and one compile thread, matching bench_ea_shuffle.py: the
    # two arms must not share an Inductor cache entry, and worker-pool
    # compiles would not see this process's is_supported patch.
    set_var("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")
    set_var("TORCHINDUCTOR_COMPILE_THREADS", "1")
    # The device run is the whole point; a stale value must not skip it.
    drop_var("TORCH_SPYRE_FRONTEND_ONLY")
    if changes:
        print("env      : " + ", ".join(changes) + " (set before torch import)")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure FP16 <-> FP32 conversion wall time on Spyre:"
        " on-device op vs CPU fallback."
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=list(DEFAULT_SHAPES),
        help="tensor shapes as ROWSxCOLS (or more dims), e.g. 2048x4096"
        " (default: %(default)s)",
    )
    parser.add_argument(
        "--directions",
        nargs="+",
        choices=DIRECTION_NAMES,
        default=list(DIRECTION_NAMES),
        help="conversion directions to measure (default: %(default)s)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=20,
        help="timed iterations per arm, after warmup (default: %(default)s)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed for the input tensors (default: %(default)s)",
    )
    out = parser.add_mutually_exclusive_group()
    out.add_argument(
        "--out",
        type=Path,
        default=None,
        help="JSON results file (default: bench_dtype_conversion_<timestamp>.json)",
    )
    out.add_argument("--no-out", action="store_true", help="do not write a JSON file")
    return parser.parse_args(argv)


def _parse_shape(text: str) -> tuple[int, ...]:
    try:
        shape = tuple(int(d) for d in text.lower().split("x"))
    except ValueError:
        raise SystemExit(f"bad shape {text!r}: expected e.g. 2048x4096") from None
    if not shape or any(d <= 0 for d in shape):
        raise SystemExit(f"bad shape {text!r}: every dimension must be positive")
    return shape


def _git_sha(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _patch_is_supported(pairs: set[tuple[Any, Any]]) -> Callable[[], None]:
    """Make ``DtypeOpTable.is_supported`` reject ``pairs``; return the undo.

    The to_dtype lowering checks this table to pick between the on-device op
    and the CPU fallback (``torch_spyre/_inductor/lowering.py``), so rejecting
    a pair sends exactly that conversion down the pre-epic fallback branch.
    Everything else keeps the original answer.
    """
    from torch_spyre._inductor.dtype_ops import DtypeOpTable

    original = DtypeOpTable.is_supported.__func__

    def _patched(cls, src_dtype, dst_dtype):
        if (src_dtype, dst_dtype) in pairs:
            return False
        return original(cls, src_dtype, dst_dtype)

    DtypeOpTable.is_supported = classmethod(_patched)

    def undo() -> None:
        DtypeOpTable.is_supported = classmethod(original)

    return undo


def _time_arm(
    torch: Any,
    synchronize: Any,
    compiled: Any,
    x: Any,
    iters: int,
) -> ArmResult:
    """Wall time of ``compiled(x)``, each iteration between synchronizations."""
    with torch.no_grad():
        for _ in range(WARMUP_ITERS):
            compiled(x)
        times = []
        for _ in range(iters):
            synchronize()
            t0 = time.perf_counter()
            compiled(x)
            synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
    return ArmResult(
        arm="",
        iters=iters,
        min_ms=min(times),
        median_ms=statistics.median(times),
        mean_ms=statistics.fmean(times),
        max_ms=max(times),
    )


def _run_case(
    torch: Any,
    device: Any,
    synchronize: Any,
    direction: str,
    src_dtype: Any,
    dst_dtype: Any,
    shape: tuple[int, ...],
    args: argparse.Namespace,
) -> CaseResult:
    res = CaseResult(direction=direction, shape=shape, numel=math.prod(shape))
    torch.manual_seed(args.seed)
    x_cpu = torch.randn(shape, dtype=src_dtype)
    x = x_cpu.to(device)
    expected = x_cpu.to(dst_dtype)

    def convert(x):
        return x.to(dst_dtype)

    def check(out: Any, arm: str) -> None:
        if not torch.allclose(
            out.cpu(), expected, rtol=ALLCLOSE_RTOL, atol=ALLCLOSE_ATOL
        ):
            raise RuntimeError(
                f"{direction} {arm} arm: values differ from CPU reference"
            )

    try:
        # Arm 1 -- after: the on-device conversion op.
        torch._dynamo.reset()
        torch._dynamo.reset_code_caches()
        compiled = torch.compile(convert, backend="inductor")
        check(compiled(x), "device")
        res.device = _time_arm(torch, synchronize, compiled, x, args.iters)
        res.device.arm = "device"

        # Arm 2 -- before: the same compile with the pair rejected, so the
        # lowering takes the to_dtype_cpu eager fallback.
        undo = _patch_is_supported({(src_dtype, dst_dtype)})
        try:
            torch._dynamo.reset()
            torch._dynamo.reset_code_caches()
            compiled = torch.compile(convert, backend="inductor")
            check(compiled(x), "cpu")
            res.cpu = _time_arm(torch, synchronize, compiled, x, args.iters)
            res.cpu.arm = "cpu"
        finally:
            undo()
    except Exception as exc:
        res.status = "failed"
        res.error = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        torch._dynamo.reset()
    return res


def _fmt_numel(numel: int) -> str:
    if numel >= 1 << 20:
        return f"{numel / (1 << 20):.1f}M"
    if numel >= 1 << 10:
        return f"{numel / (1 << 10):.1f}K"
    return str(numel)


def _print_report(results: list[CaseResult], args: argparse.Namespace) -> None:
    print(
        f"\n{'direction':<12} {'shape':<14} {'elems':>7}"
        f" {'device ms':>18} {'cpu ms':>18} {'speedup':>8}"
    )
    print(
        f"{'':<12} {'':<14} {'':>7}"
        f" {'(min/med of ' + str(args.iters) + ')':>18}"
        f" {'(min/med of ' + str(args.iters) + ')':>18} {'(min/min)':>8}"
    )
    for res in results:
        shape = "x".join(str(d) for d in res.shape)
        if res.status != "ok":
            print(
                f"{res.direction:<12} {shape:<14} {_fmt_numel(res.numel):>7}"
                f"  FAILED: {res.error}"
            )
            continue
        dev = f"{res.device.min_ms:.3f}/{res.device.median_ms:.3f}"
        cpu = f"{res.cpu.min_ms:.3f}/{res.cpu.median_ms:.3f}"
        print(
            f"{res.direction:<12} {shape:<14} {_fmt_numel(res.numel):>7}"
            f" {dev:>18} {cpu:>18} {res.speedup:>7.2f}x"
        )
    ok = [r for r in results if r.status == "ok"]
    if ok:
        speedups = [r.speedup for r in ok if r.speedup is not None]
        if speedups:
            print(
                f"\nspeedup (cpu_min / device_min): min {min(speedups):.2f}x"
                f"  median {statistics.median(speedups):.2f}x"
                f"  max {max(speedups):.2f}x  over {len(speedups)} case(s)"
            )
        best_pct = 100.0 * (1.0 - 1.0 / max(speedups)) if speedups else 0.0
        print(
            "note: percent improvement per case is 1 - 1/speedup;"
            f" the best case is a {best_pct:.0f}% reduction in conversion wall time"
        )


def _write_json(
    path: Path,
    results: list[CaseResult],
    args: argparse.Namespace,
    torch: Any,
    torch_spyre_path: str,
    torch_spyre_version: str,
) -> None:
    payload = {
        "meta": {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "torch_version": torch.__version__,
            "torch_spyre_version": torch_spyre_version,
            "torch_spyre_path": torch_spyre_path,
            "git_sha": _git_sha(_HERE),
            "iters": args.iters,
            "warmup_iters": WARMUP_ITERS,
            "seed": args.seed,
            "shapes": args.shapes,
            "directions": args.directions,
        },
        "cases": [
            {
                "direction": r.direction,
                "shape": list(r.shape),
                "numel": r.numel,
                "status": r.status,
                "error": r.error,
                "device": r.device.__dict__ if r.device else None,
                "cpu": r.cpu.__dict__ if r.cpu else None,
                "speedup": r.speedup,
            }
            for r in results
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"results  : {path}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    shapes = [_parse_shape(s) for s in args.shapes]
    _prepare_env()

    import torch
    import torch_spyre
    from torch_spyre.constants import DEVICE_NAME
    from torch_spyre.streams import synchronize

    directions = {
        "fp16_to_fp32": (torch.float16, torch.float32),
        "fp32_to_fp16": (torch.float32, torch.float16),
    }

    device = torch.device(DEVICE_NAME)
    print(f"python   : {sys.version.split()[0]}")
    print(f"torch    : {torch.__version__}")
    print(
        f"torch_spyre: {getattr(torch_spyre, '__version__', 'unknown')}"
        f" (git {_git_sha(_HERE)})"
    )
    probe = torch.zeros(64, dtype=torch.float16, device=device)
    probe.cpu()
    print(f"device   : {device} probe ok (fp16 zeros roundtrip)")
    print(
        f"cases    : {len(args.directions)} direction(s) x {len(shapes)} shape(s)"
        f" x 2 arms, {args.iters} timed iteration(s) each"
    )

    results: list[CaseResult] = []
    total = len(args.directions) * len(shapes)
    idx = 0
    for direction in args.directions:
        src_dtype, dst_dtype = directions[direction]
        for shape in shapes:
            idx += 1
            res = _run_case(
                torch, device, synchronize, direction, src_dtype, dst_dtype, shape, args
            )
            results.append(res)
            if res.status == "ok":
                print(
                    f"[{idx}/{total}] {direction} {'x'.join(map(str, shape))}:"
                    f" device {res.device.min_ms:.3f} ms,"
                    f" cpu {res.cpu.min_ms:.3f} ms,"
                    f" {res.speedup:.2f}x"
                )
            else:
                print(
                    f"[{idx}/{total}] {direction} {'x'.join(map(str, shape))}:"
                    f" FAILED {res.error}"
                )

    _print_report(results, args)

    out_path = args.out
    if out_path is None and not args.no_out:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = Path(f"bench_dtype_conversion_{stamp}.json")
    if out_path is not None:
        _write_json(
            out_path,
            results,
            args,
            torch,
            str(Path(torch_spyre.__file__).resolve().parent),
            getattr(torch_spyre, "__version__", "unknown"),
        )
    failures = [r for r in results if r.status != "ok"]
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
