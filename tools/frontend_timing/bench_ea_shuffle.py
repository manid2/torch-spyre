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
"""Measure and profile the ``insert_ea_shuffle`` pre-scheduling pass.

Compiles every per-op case captured from the model YAMLs in
``tests/resource/models/`` and reports the wall-clock cost of the
``insert_ea_shuffle`` Inductor pass
(``torch_spyre/_inductor/element_arrangement.py``), using the timing events
the compiler already records (``torch_spyre/_inductor/timing_recorder.py``).

Usage (on a pod with a Spyre device and the runtime stack; nothing here can
run on a machine without the device):

    python3 tools/frontend_timing/bench_ea_shuffle.py
    python3 tools/frontend_timing/bench_ea_shuffle.py \\
        --models granite-4.1-8b --filter torch.mul --repeat 1
    python3 tools/frontend_timing/bench_ea_shuffle.py --frontend-only
    python3 tools/frontend_timing/bench_ea_shuffle.py --profile --repeat 1
    python3 tools/frontend_timing/bench_ea_shuffle.py --runtime-iters 10
    python3 tools/frontend_timing/bench_ea_shuffle.py --disable-pass --runtime-iters 10
    python3 tools/frontend_timing/bench_ea_shuffle.py --analyze-patterns
    python3 tools/frontend_timing/bench_ea_shuffle.py --optimize-shuffling --runtime-iters 10

Defaults to the three model YAMLs requested for this measurement
(granite-4.1-8b, gemma-4-26B-A4B-it, gpt-oss-20b), three compiles per case,
full compile plus device run, and a JSON results file in the current
directory. ``--frontend-only`` compiles without launching kernels: the pass
runs before the backend compiler, so its timings are identical, and a
``RuntimeError`` naming ``TORCH_SPYRE_FRONTEND_ONLY`` at invoke is success.

Protocol notes:

- Cases are the per-op captures from real HF model traces: each ``cases[]``
  entry is one ATen op with its real shapes and dtypes. There is no layer
  stacking and no weights; a "model" sweep is a loop over its cases.
- Inputs are built like the v1 model-ops tests (``tests/models/runner.py``):
  contiguous tensors from the captured shapes/dtypes. Captured strides and
  ``storage_offset`` are not recreated, and adapter ``arg_arrangements``
  (v2-only special input placements, e.g. quantized ``_scaled_mm`` weights)
  are not applied. Pass cost is driven by graph structure (op count, EA mix),
  not by host input strides, but the fidelity is shape/dtype-level, not
  layout-level.
- No cross-model dedupe (the pytest run dedupes), so per-model case counts
  differ from pytest's.
- A 0-shuffle case still pays the pass's scan of every op; its self time
  measures that no-op path. Most single-op cases are expected to be a fast
  no-op -- that is the correct measurement, not a tool bug.
- ``shuffles_inserted`` is an indicator, not a guarantee: it is the pass
  event's ``output_operations - input_operations``, and each inserted shuffle
  is realized as a new op in ``graph.operations``.
- ``--runtime-iters N`` additionally measures device execution: after the
  compile repeats, the compiled callable runs N more times, each timed
  between ``torch_spyre`` stream synchronizations, and the per-case min and
  median are reported. That is the runtime cost of the whole compiled op,
  shuffles included; compare it against a ``--disable-pass`` run to isolate
  what the inserted shuffles cost (or save) at runtime.
- ``--disable-pass`` replaces ``insert_ea_shuffle`` with a name-preserving
  no-op before the first compile, so the timing event keeps its name (self
  time ~0, shuffles 0) and every other number is comparable. Run it as the
  B arm of an A/B: same command plus ``--disable-pass``, then diff the JSON.
- ``--analyze-patterns`` classifies every shuffle the pass inserts into the
  optimization patterns from the ``mk/ea-shuffle-optimize`` branch's
  ``optimize_shuffling`` pass (read-only, nothing is rewritten):

  1. ``dead`` -- no readers and not a graph output;
  2. ``noop`` -- the source already has the shuffle's target layout;
  3. ``chain`` -- the shuffle's source is itself a shuffle (A->B->C
     collapses, STANDARD->staggered->STANDARD cancels);
  4. ``duplicate`` -- another shuffle already copies the same source into
     the same layout (includes the deliberate per-loop shuffles the pass
     inserts for looped consumers);
  5. ``cast_sinkable`` -- the upcast-then-shuffle-back pattern: the source
     is a staggered fp32 upcast whose shuffle to STANDARD could instead be
     sunk to the narrow fp16 side of the cast (the bracket conversion;
     halves the traffic rather than removing it).

  Counts and shuffle traffic are reported per case, per model and overall,
  so the patterns worth optimizing are ranked by how much of the model's
  shuffle traffic they explain. The classifier runs inside the pass's timed
  region, so ``self_ms`` from an ``--analyze-patterns`` run is an upper
  bound; measure pure pass timings without the flag.
- ``--optimize-shuffling`` is the before/after measurement for the flag-gated
  ``optimize_shuffling`` pass (``torch_spyre/_inductor/ea_shuffle_optimize.py``,
  ported from the ``mk/ea-shuffle-optimize`` branch): each case compiles
  twice, once baseline and once with ``config.optimize_shuffling`` on,
  interleaved in this one process. The report is a per-model table of case,
  input shapes, shuffles before -> after, which rewrites ran (technique and
  count), and device runtime before -> after with the percent delta, plus a
  decision summary: total shuffles removed, rewrites by technique, total
  runtime delta, and improved/unchanged/regressed case counts. That is the
  evidence for whether a dedicated optimization pass is worth its cost model
  or whether only small local fixes are justified. Combine with
  ``--runtime-iters`` (without it the table compares compile-side numbers
  only).
- Env vars read at import time (cold Inductor caches, single compile thread,
  frontend-only) are normalized before torch is imported; all torch imports
  in this script are lazy for that reason.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = _HERE.parent.parent
DEFAULT_MODELS = (
    "granite-4.1-8b.yaml",
    "gemma-4-26B-A4B-it.yaml",
    "gpt-oss-20b.yaml",
)
PASS_EVENT = "pass:CustomPreSchedulingPasses:insert_ea_shuffle"
PIPELINE_EVENT = "pipeline:CustomPreSchedulingPasses"
COMPILE_EVENT = "stage:compile_fx:spyre_compile"
#: Source files whose cProfile rows are shown in --profile mode.
PROFILE_FILES = (
    "torch_spyre/_inductor/element_arrangement.py",
    "torch_spyre/_inductor/pass_utils.py",
    "torch_spyre/_inductor/loop_node.py",
    "torch_spyre/_inductor/loop_queries.py",
)
#: EA-shuffle optimization patterns, mirroring the techniques implemented by
#: the ``optimize_shuffling`` pass on the ``mk/ea-shuffle-optimize`` branch.
PATTERN_KEYS = ("dead", "noop", "chain", "duplicate", "cast_sinkable", "other")

#: Pattern findings appended by the analyzer wrapper, one dict per compile.
_PATTERN_FINDINGS: list[dict[str, Any]] = []


@dataclass
class RepeatMeasure:
    """One compile of one case, as seen by the timing recorder."""

    wall_ms: float
    self_ms: float
    inclusive_ms: float
    pipeline_ms: float
    compile_ms: float
    input_operations: int | None
    output_operations: int | None
    shuffles_inserted: int | None
    event_count: int


@dataclass
class CaseResult:
    """Everything measured for one YAML case."""

    model: str
    yaml: str
    name: str
    op: str
    marks: list[str]
    status: str = "ok"
    error: str | None = None
    repeats: list[RepeatMeasure] = field(default_factory=list)
    runtime_ms_min: float | None = None
    runtime_ms_median: float | None = None
    patterns: dict[str, Any] | None = None
    arm: str = "single"
    shapes: list[str] = field(default_factory=list)
    rewrites: list[dict[str, Any]] | None = None
    shuffles_remaining: int | None = None


@dataclass
class _Runtime:
    """Torch-side handles, imported lazily so env vars can be set first."""

    torch: Any
    device: Any
    runner: Any
    op_registry: Any
    config: Any
    timing_recorder: Any
    synchronize: Any
    ea_optimize: Any
    torch_spyre_path: str
    torch_spyre_version: str


def _prepare_env(frontend_only: bool) -> None:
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

    # Cold compiles, and one compile thread: worker-pool compiles do not share
    # this process's timing recorder, which would silently drop pass events.
    set_var("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")
    set_var("TORCHINDUCTOR_COMPILE_THREADS", "1")
    if frontend_only:
        set_var("TORCH_SPYRE_FRONTEND_ONLY", "1")
    else:
        # A stale value must not silently skip the device run.
        drop_var("TORCH_SPYRE_FRONTEND_ONLY")
    # Timing is enabled in-process via config.patch; the atexit hook must not
    # dump an unasked-for record.
    drop_var("TORCH_SPYRE_TIMING_OUT")
    if changes:
        print("env      : " + ", ".join(changes) + " (set before torch import)")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure the insert_ea_shuffle pass on captured model ops."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="model YAML basenames, stems or paths under tests/resource/models/"
        " (default: %(default)s)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="torch-spyre checkout root (default: inferred from this script)",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="compiles per case; min and median are reported (default: 3)",
    )
    out = parser.add_mutually_exclusive_group()
    out.add_argument(
        "--out",
        type=Path,
        default=None,
        help="JSON results file (default: bench_ea_shuffle_<timestamp>.json)",
    )
    out.add_argument(
        "--no-out", action="store_true", help="do not write a JSON results file"
    )
    parser.add_argument(
        "--include-bf16",
        action="store_true",
        help="include cases marked bf16operation (default: skip them, matching"
        " pytest_models.ini's -m 'not bf16operation')",
    )
    parser.add_argument(
        "--frontend-only",
        action="store_true",
        help="compile without launching kernels (TORCH_SPYRE_FRONTEND_ONLY=1);"
        " pass timings are identical, the backend run is skipped",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="cProfile the compiles and print hot spots inside"
        " element_arrangement.py and its helpers (inflates times; combine"
        " with --repeat 1)",
    )
    parser.add_argument(
        "--filter",
        default=None,
        help="run only cases whose name or op contains this substring",
    )
    parser.add_argument(
        "--runtime-iters",
        type=int,
        default=0,
        help="after the compile repeats, run each compiled op this many more"
        " times, timed between device synchronizations, and report per-case"
        " device runtime (default: 0, off)",
    )
    parser.add_argument(
        "--disable-pass",
        action="store_true",
        help="replace insert_ea_shuffle with a no-op before compiling (A/B"
        " arm; the timing event keeps its name, so numbers stay comparable)",
    )
    parser.add_argument(
        "--analyze-patterns",
        action="store_true",
        help="classify every inserted shuffle into the optimize_shuffling"
        " patterns (dead, noop, chain, duplicate, cast_sinkable) and report"
        " counts and traffic per model; read-only",
    )
    parser.add_argument(
        "--optimize-shuffling",
        action="store_true",
        help="A/B measurement of the flag-gated optimize_shuffling pass"
        " (torch_spyre/_inductor/ea_shuffle_optimize.py): each case compiles"
        " twice, once baseline and once with the optimizer on, interleaved in"
        " this process; prints a per-model table of shuffles before/after,"
        " which rewrites ran, and runtime before/after",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=15,
        help="slowest cases to list per model (default: 15)",
    )
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="print the selected cases and exit (no torch needed)",
    )
    parser.add_argument(
        "--dump-recorder",
        type=Path,
        default=None,
        help="also write the full timing record to this path"
        " (timing_recorder.dump_and_finalize)",
    )
    return parser.parse_args(argv)


def _resolve_repo_root(repo_root: Path) -> Path:
    root = repo_root.resolve()
    for probe in ("tests/models/runner.py", "tests/resource/models"):
        if not (root / probe).exists():
            raise SystemExit(
                f"{probe} not found under {root}; pass --repo-root pointing at a"
                " torch-spyre checkout"
            )
    return root


def _parse_marks(case: dict[str, Any]) -> list[str]:
    marks = case.get("marks")
    if isinstance(marks, str):
        return [marks.strip()] if marks.strip() else []
    if isinstance(marks, (list, tuple)):
        return [m.strip() for m in marks if isinstance(m, str) and m.strip()]
    return []


def _load_cases(repo_root: Path, model_names: list[str]) -> list[Any]:
    from tests.models.model_cases_loader import load_all_cases, models_dir

    mdir = models_dir(repo_root)
    wanted: dict[Path, str] = {}
    for name in model_names:
        candidate = Path(name)
        if not candidate.is_file():
            suffix = "" if name.endswith(".yaml") else ".yaml"
            candidate = mdir / (name + suffix)
        if not candidate.is_file():
            available = sorted(p.name for p in mdir.glob("*.yaml"))
            raise SystemExit(
                f"model {name!r} not found; available: {' '.join(available)}"
            )
        wanted[candidate.resolve()] = candidate.name
    # load_all_cases prints every YAML path it globs; keep the report clean.
    with contextlib.redirect_stdout(io.StringIO()):
        all_cases = load_all_cases(repo_root)
    return [c for c in all_cases if c.source_path.resolve() in wanted]


def _import_runtime(repo_root: Path) -> _Runtime:
    import torch
    import torch_spyre
    from torch_spyre._inductor import (
        config,
        ea_shuffle_optimize,
        timing_recorder,
    )
    from torch_spyre.constants import DEVICE_NAME
    from torch_spyre.streams import synchronize

    import tests.models.model_cases_loader as mcl
    import tests.models.op_registry as op_registry
    import tests.models.runner as runner

    # Guard against a site-packages "tests" package shadowing the checkout.
    models_file = Path(mcl.__file__).resolve()
    if repo_root.resolve() not in models_file.parents:
        raise SystemExit(
            f"tests.models resolved to {models_file}, outside {repo_root};"
            " pass --repo-root pointing at the intended checkout"
        )

    # v1 test parity: model graphs recompile a lot in one process.
    torch._dynamo.config.accumulated_recompile_limit = 4096

    return _Runtime(
        torch=torch,
        device=torch.device(DEVICE_NAME),
        runner=runner,
        op_registry=op_registry,
        config=config,
        timing_recorder=timing_recorder,
        synchronize=synchronize,
        ea_optimize=ea_shuffle_optimize,
        torch_spyre_path=str(Path(torch_spyre.__file__).resolve().parent),
        torch_spyre_version=getattr(torch_spyre, "__version__", "unknown"),
    )


def _disable_ea_shuffle_pass() -> str:
    """Replace insert_ea_shuffle with a name-preserving no-op.

    Must run before the first compile: ``CustomPreSchedulingPasses`` builds
    its pass list from this module global when ``enable_spyre_context`` first
    instantiates it. Keeping ``__name__`` means the timing event keeps its
    name, so an A/B run's numbers line up column for column (self time ~0,
    shuffles 0).
    """
    from torch_spyre._inductor import passes as spyre_passes

    original = spyre_passes.insert_ea_shuffle

    def _disabled_ea_shuffle(graph: Any) -> None:
        return None

    _disabled_ea_shuffle.__name__ = original.__name__
    _disabled_ea_shuffle.__doc__ = "no-op stand-in for insert_ea_shuffle"
    spyre_passes.insert_ea_shuffle = _disabled_ea_shuffle
    return f"{original.__module__}.{original.__name__}"


def _stl_key(stl: Any) -> tuple:
    """Identity of a SpyreTensorLayout as a comparable tuple."""
    return (
        stl.element_arrangement,
        tuple(stl.device_size),
        tuple(stl.stride_map),
        stl.device_dtype,
    )


def _classify_ea_shuffles(graph: Any) -> dict[str, Any]:
    """Classify the shuffles ``insert_ea_shuffle`` just inserted. Read-only.

    A read-only port of the detection halves of the ``optimize_shuffling``
    pass from the ``mk/ea-shuffle-optimize`` branch, adapted to committed
    layouts (``buf.get_layout()``) as current main has them. Nothing is
    rewritten; the counts say which optimization patterns the compiled graph
    actually contains.
    """
    from torch._inductor.dependencies import MemoryDep
    from torch._inductor.ir import ComputedBuffer, Pointwise
    from torch_spyre._C import ElementArrangement, get_device_size_in_bytes
    from torch_spyre._inductor.constants import STAGGERED_EAS
    from torch_spyre._inductor.dtype_ops import DtypeOpTable
    from torch_spyre._inductor.element_arrangement import (
        _committed_stl,
        _memory_reads,
    )
    from torch_spyre._inductor.errors import Unsupported

    def get_buf(name: str) -> Any:
        buf = graph.try_get_buffer(name)
        return graph.graph_inputs.get(name) if buf is None else buf

    def reader_ops(name: str) -> list[Any]:
        readers = []
        for op in graph.operations:
            if op.get_name() == name:
                continue
            try:
                reads = op.get_read_writes().reads
            except Exception:  # no read/write metadata: cannot read ``name``
                continue
            if any(isinstance(d, MemoryDep) and d.name == name for d in reads):
                readers.append(op)
        return readers

    def is_cast_sinkable(shuffle_name: str, src_name: str) -> bool:
        """The upcast-then-shuffle-back pattern (branch technique 5).

        ``x (STANDARD fp16) -upcast-> s (staggered fp32) -shuffle-> STANDARD``
        could instead shuffle the narrow fp16 side and let the cast's bracket
        conversion produce STANDARD, halving the shuffled bytes.
        """
        s = get_buf(src_name)
        if not isinstance(s, ComputedBuffer) or not isinstance(s.data, Pointwise):
            return False
        if src_name in outputs:
            return False
        s_stl = _committed_stl(graph, src_name)
        if s_stl is None or s_stl.element_arrangement not in STAGGERED_EAS:
            return False
        rw = s.get_read_writes()
        reads = [d for d in rw.reads if isinstance(d, MemoryDep)]
        if len(reads) != 1 or reads[0].index != next(iter(rw.writes)).index:
            return False
        # The upcast's only consumer must be this shuffle.
        if [r.get_name() for r in reader_ops(src_name)] != [shuffle_name]:
            return False
        x = get_buf(reads[0].name)
        x_stl = _committed_stl(graph, reads[0].name)
        if x_stl is None or x_stl.element_arrangement != ElementArrangement.STANDARD:
            return False
        x_dtype, s_dtype = x.get_dtype(), s.get_dtype()
        if x_dtype == s_dtype:
            return False
        # Only the fp16 -> fp32 direction narrows the shuffled data.
        if get_device_size_in_bytes(x_stl) >= get_device_size_in_bytes(s_stl):
            return False
        for candidate in STAGGERED_EAS:
            try:
                produced = DtypeOpTable.ea_map(x_dtype, s_dtype, candidate)
            except Unsupported:
                continue
            if produced == ElementArrangement.STANDARD:
                return True
        return False

    outputs = set(graph.get_output_names())
    shuffles = [op for op in graph.operations if getattr(op, "ea_shuffle", False)]
    counts = dict.fromkeys(PATTERN_KEYS, 0)
    total_bytes = 0
    optimizable_bytes = 0
    seen: dict[tuple, int] = {}
    for op in shuffles:
        name = op.get_name()
        reads = _memory_reads(op)
        src_name = reads[0].name if len(reads) == 1 else None
        out_stl = _committed_stl(graph, name)
        nbytes = get_device_size_in_bytes(out_stl) if out_stl is not None else 0
        total_bytes += nbytes
        pattern = "other"
        if src_name is not None and out_stl is not None:
            src_stl = _committed_stl(graph, src_name)
            readers = reader_ops(name)
            if not readers and name not in outputs:
                pattern = "dead"
            elif (
                name not in outputs
                and src_stl is not None
                and _stl_key(src_stl) == _stl_key(out_stl)
            ):
                pattern = "noop"
            elif (
                getattr(get_buf(src_name), "ea_shuffle", False)
                and src_name not in outputs
            ):
                pattern = "chain"
            else:
                key = (src_name, *_stl_key(out_stl))
                seen[key] = seen.get(key, 0) + 1
                if seen[key] > 1:
                    pattern = "duplicate"
                elif is_cast_sinkable(name, src_name):
                    pattern = "cast_sinkable"
        counts[pattern] += 1
        if pattern != "other":
            optimizable_bytes += nbytes
    return {
        "shuffles": len(shuffles),
        "counts": counts,
        "bytes": total_bytes,
        "optimizable_bytes": optimizable_bytes,
    }


def _install_pattern_analyzer() -> str:
    """Wrap insert_ea_shuffle with the read-only pattern classifier.

    Must run before the first compile builds the pass list. Keeping
    ``__name__`` means the timing event keeps its name. The classifier runs
    inside the pass's timed region, so ``self_ms`` from an
    ``--analyze-patterns`` run is an upper bound; measure pure pass timings
    without the flag.
    """
    from torch_spyre._inductor import passes as spyre_passes

    original = spyre_passes.insert_ea_shuffle

    def _analyzing_ea_shuffle(graph: Any) -> None:
        original(graph)
        try:
            _PATTERN_FINDINGS.append(_classify_ea_shuffles(graph))
        except Exception as exc:  # never let analysis break the compile
            _PATTERN_FINDINGS.append({"error": f"{type(exc).__name__}: {exc}"[:300]})

    _analyzing_ea_shuffle.__name__ = original.__name__
    _analyzing_ea_shuffle.__doc__ = original.__doc__
    spyre_passes.insert_ea_shuffle = _analyzing_ea_shuffle
    return f"{original.__module__}.{original.__name__}"


def _merge_pattern_findings(findings: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum the per-compile findings of one case (a graph break means >1)."""
    merged: dict[str, Any] = {
        "graphs": len(findings),
        "shuffles": 0,
        "counts": dict.fromkeys(PATTERN_KEYS, 0),
        "bytes": 0,
        "optimizable_bytes": 0,
        "errors": [],
    }
    for finding in findings:
        if "error" in finding:
            merged["errors"].append(finding["error"])
            continue
        merged["shuffles"] += finding["shuffles"]
        merged["bytes"] += finding["bytes"]
        merged["optimizable_bytes"] += finding["optimizable_bytes"]
        for key in PATTERN_KEYS:
            merged["counts"][key] += finding["counts"][key]
    return merged


def _aggregate_patterns(results: list[CaseResult]) -> dict[str, Any] | None:
    """Pattern totals over the cases that produced findings."""
    case_patterns = [r.patterns for r in results if r.patterns is not None]
    if not case_patterns:
        return None
    # _merge_pattern_findings counts entries; here each entry is one case.
    agg = _merge_pattern_findings(case_patterns)  # type: ignore[arg-type]
    agg["cases"] = agg.pop("graphs")
    return agg


def _git_sha(repo_root: Path) -> str:
    import subprocess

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


def _print_diagnostics(rt: _Runtime, args: argparse.Namespace, repo_root: Path) -> None:
    torch = rt.torch
    print(f"python   : {sys.version.split()[0]}")
    print(f"torch    : {torch.__version__}")
    print(
        f"torch_spyre: {rt.torch_spyre_version} from {rt.torch_spyre_path}"
        f" (git {_git_sha(repo_root)})"
    )
    print(f"repo root: {repo_root}")
    mode = (
        "frontend-only (compile, no kernel launch)"
        if args.frontend_only
        else ("full compile + device run")
    )
    print(f"mode     : {mode}")
    try:
        probe = torch.zeros(64, dtype=torch.float16, device=rt.device)
        probe.cpu()
        print(f"device   : {rt.device} probe ok (fp16 zeros roundtrip)")
    except Exception as exc:
        if args.frontend_only:
            print(f"device   : {rt.device} probe FAILED ({exc}); continuing")
        else:
            raise SystemExit(f"device probe failed on {rt.device}: {exc}") from exc


def _to_spyre(arg: Any, torch: Any, device: Any) -> Any:
    """Move tensors (and tensor lists) to the device; scalars pass through."""
    if isinstance(arg, list):
        return [x.to(device) if torch.is_tensor(x) else x for x in arg]
    if torch.is_tensor(arg):
        return arg.to(device)
    return arg


def _collect_measure(rt: _Runtime, start: int, wall_ms: float) -> RepeatMeasure:
    """Read the pass events one compile appended to the recorder.

    ``_close_event`` only fills ``inclusive_ns``; ``self_ns`` is computed by
    ``finalize()``, which is idempotent and safe to call per case.
    """
    recorder = rt.timing_recorder.RECORDER
    recorder.finalize()
    passes = []
    pipeline_ns = 0
    compile_ns = 0
    for event in recorder.events[start:]:
        if event.name == PASS_EVENT:
            passes.append(event)
        elif event.name == PIPELINE_EVENT:
            pipeline_ns += event.inclusive_ns
        elif event.name == COMPILE_EVENT:
            compile_ns += event.inclusive_ns
    first = passes[0] if passes else None
    inp = first.meta.get("input_operations") if first else None
    out = first.meta.get("output_operations") if first else None
    return RepeatMeasure(
        wall_ms=wall_ms,
        self_ms=sum(e.self_ns for e in passes) / 1e6,
        inclusive_ms=sum(e.inclusive_ns for e in passes) / 1e6,
        pipeline_ms=pipeline_ns / 1e6,
        compile_ms=compile_ns / 1e6,
        input_operations=inp,
        output_operations=out,
        shuffles_inserted=(out - inp) if inp is not None and out is not None else None,
        event_count=len(passes),
    )


def _input_shapes(case: dict[str, Any]) -> list[str]:
    """Compact display of a case's captured input shapes (tensors and lists)."""
    shapes = []
    for inp in case.get("inputs", []):
        if "tensor" in inp:
            shapes.append("x".join(str(d) for d in inp["tensor"]["shape"]))
        elif "tensor_list" in inp and inp["tensor_list"]:
            inner = ",".join(
                "x".join(str(d) for d in t["shape"]) for t in inp["tensor_list"]
            )
            shapes.append(f"[{inner}]")
    return shapes


def _run_case(
    lc: Any,
    rt: _Runtime,
    args: argparse.Namespace,
    profiler: Any,
    arm: str = "single",
) -> CaseResult:
    torch = rt.torch
    case: dict[str, Any] = lc.case
    defaults: dict[str, Any] = lc.defaults
    res = CaseResult(
        model=lc.model,
        yaml=lc.source_path.name,
        name=str(case.get("name", "<unnamed>")),
        op=str(case.get("op", "<no op>")),
        marks=_parse_marks(case),
        arm=arm,
        shapes=_input_shapes(case),
    )
    if "bf16operation" in res.marks and not args.include_bf16:
        res.status = "skipped_bf16"
        return res
    adapter = rt.op_registry.OP_REGISTRY.get(res.op)
    if adapter is None:
        res.status = "missing_op"
        res.error = "op not in tests/models/op_registry.py OP_REGISTRY"
        return res
    try:
        seed = case.get("seed", defaults.get("seed"))
        dtype = rt.runner.parse_dtype(case.get("dtype", defaults.get("dtype", "fp16")))
        sample = rt.runner.make_SampleInput(case, seed, dtype, rt.device)
        sample = sample.transform(lambda x: _to_spyre(x, torch, rt.device))
        if adapter.pre is not None:
            sample = adapter.pre(sample)

        # The A/B arms toggle the optimizer per compile; the gate reads config
        # at call time, so a patch here is honored.
        optimize = arm == "optimized"
        with (
            rt.config.patch({"optimize_shuffling": optimize})
            if arm != "single"
            else contextlib.nullcontext()
        ):
            _PATTERN_FINDINGS.clear()
            for _ in range(args.repeat):
                torch._dynamo.reset()
                torch._dynamo.reset_code_caches()
                torch.manual_seed(0xAFFE)
                start = len(rt.timing_recorder.RECORDER.events)
                mod = rt.runner._OpModule(adapter.fn).to(rt.device)
                compiled = torch.compile(mod, backend="inductor")
                t0 = time.perf_counter()
                if profiler is not None:
                    profiler.enable()
                try:
                    with torch.no_grad():
                        compiled(sample.input, *sample.args, **sample.kwargs)
                except RuntimeError as exc:
                    # Frontend-only compiles and then refuses to launch: success.
                    if not (
                        args.frontend_only and "TORCH_SPYRE_FRONTEND_ONLY" in str(exc)
                    ):
                        raise
                finally:
                    if profiler is not None:
                        profiler.disable()
                wall_ms = (time.perf_counter() - t0) * 1e3
                res.repeats.append(_collect_measure(rt, start, wall_ms))

            if args.runtime_iters > 0:
                # Device execution time of the whole compiled op, shuffles
                # included. Sync on both sides so async launch time is excluded.
                # In-place ops have already mutated the inputs during the
                # compile repeats; values do not affect execution time.
                times = []
                for _ in range(args.runtime_iters):
                    rt.synchronize()
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        compiled(sample.input, *sample.args, **sample.kwargs)
                    rt.synchronize()
                    times.append((time.perf_counter() - t0) * 1e3)
                res.runtime_ms_min = min(times)
                res.runtime_ms_median = statistics.median(times)

        if args.analyze_patterns and _PATTERN_FINDINGS:
            res.patterns = _merge_pattern_findings(list(_PATTERN_FINDINGS))
        if arm == "optimized":
            # What the optimizer did on the last compile of this case.
            res.rewrites = list(rt.ea_optimize.LAST_REWRITES)
            res.shuffles_remaining = rt.ea_optimize.LAST_STATS.get("remaining", 0)
        elif arm == "baseline" and res.repeats:
            res.shuffles_remaining = res.repeats[-1].shuffles_inserted or 0

        if not res.repeats:
            res.status = "no_pass_event"
        elif all(r.event_count for r in res.repeats):
            res.status = "ok"
        else:
            # Compiled without spyre ops (e.g. a CPU factory op): the
            # pre-scheduling pipeline never runs, so no pass event exists.
            res.status = "no_pass_event"
    except Exception as exc:
        res.status = "failed"
        res.error = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        torch._dynamo.reset()
        gc.collect()
    return res


def _fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"
    if seconds >= 60:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds}s"


def _print_progress(idx: int, total: int, res: CaseResult, t0: float) -> None:
    elapsed = time.perf_counter() - t0
    eta = _fmt_duration(elapsed / idx * (total - idx)) if idx < total else "done"
    if res.status == "skipped_bf16":
        detail = "skipped (bf16operation)"
    elif res.status in ("missing_op", "no_pass_event"):
        detail = res.status
    elif res.status == "failed":
        detail = f"FAILED {res.error}"
    elif res.repeats:
        best = min(res.repeats, key=lambda r: r.self_ms)
        ops = ""
        if best.input_operations is not None and best.output_operations is not None:
            ops = f" ops={best.input_operations}->{best.output_operations}"
        shuffles = "n/a" if best.shuffles_inserted is None else best.shuffles_inserted
        detail = (
            f"ok self={best.self_ms:.2f}ms (min of {len(res.repeats)})"
            f" shuffles={shuffles}{ops}"
        )
        if res.runtime_ms_min is not None:
            detail += f" run={res.runtime_ms_min:.2f}ms"
        if res.patterns and res.patterns["shuffles"]:
            pc = res.patterns["counts"]
            optimizable = res.patterns["shuffles"] - pc["other"]
            detail += (
                f" ea:{res.patterns['shuffles']} shuffles"
                f" ({optimizable} match a pattern)"
            )
    else:
        detail = res.status
    arm = f"[{res.arm}] " if res.arm != "single" else ""
    print(f"[{idx}/{total}]{arm} {res.model} {res.name}: {detail}  eta {eta}")


def _pair_arms(results: list[CaseResult]) -> dict[tuple, dict[str, CaseResult]]:
    """Pair the baseline and optimized CaseResults of each case."""
    by_key: dict[tuple, dict[str, CaseResult]] = {}
    for res in results:
        by_key.setdefault((res.model, res.yaml, res.name), {})[res.arm] = res
    return by_key


def _rewrite_summary(rewrites: list[dict[str, Any]] | None) -> str:
    if not rewrites:
        return "-"
    counts: dict[str, int] = {}
    for rw in rewrites:
        counts[rw["technique"]] = counts.get(rw["technique"], 0) + 1
    return ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))


def _print_ab_report(results: list[CaseResult], args: argparse.Namespace) -> None:
    """The before/after table for --optimize-shuffling."""
    by_key = _pair_arms(results)
    models_seen: list[str] = []
    for model, _, _ in by_key:
        if model not in models_seen:
            models_seen.append(model)

    compared = improved = unchanged = regressed = 0
    total_a = total_b = 0.0
    technique_counts: dict[str, int] = {}
    shuffles_a = shuffles_b = 0

    for model in models_seen:
        pairs = [v for (m, _, _), v in by_key.items() if m == model]
        ok_pairs = [v for v in pairs if v.get("baseline", None) and v.get("optimized")]
        first = next(iter(pairs[0].values())) if pairs else None
        yaml = first.yaml if first else ""
        print(f"\n== {model}  ({yaml})  [optimize_shuffling A/B]")
        rows = []
        for arms in ok_pairs:
            base, opt = arms["baseline"], arms["optimized"]
            if base.status != "ok" or opt.status != "ok":
                continue
            compared += 1
            sa = base.shuffles_remaining or 0
            sb = opt.shuffles_remaining or 0
            shuffles_a += sa
            shuffles_b += sb
            for rw in opt.rewrites or []:
                technique_counts[rw["technique"]] = (
                    technique_counts.get(rw["technique"], 0) + 1
                )
            ra, rb = base.runtime_ms_min, opt.runtime_ms_min
            delta = ""
            if ra is not None and rb is not None:
                total_a += ra
                total_b += rb
                if ra > 0:
                    pct = 100.0 * (rb - ra) / ra
                    delta = f"{pct:+.0f}%"
                    if rb < ra * 0.98:
                        improved += 1
                    elif rb > ra * 1.02:
                        regressed += 1
                    else:
                        unchanged += 1
            rows.append(
                (
                    base.name,
                    ",".join(base.shapes)[:28],
                    f"{sa} -> {sb}",
                    _rewrite_summary(opt.rewrites),
                    f"{ra:.2f} -> {rb:.2f}"
                    if ra is not None and rb is not None
                    else "-",
                    delta,
                )
            )

        # Most-saved first; cases without runtime data keep their order.
        def _delta_key(row: tuple) -> float:
            try:
                return float(row[5].rstrip("%"))
            except ValueError:
                return 0.0

        rows.sort(key=_delta_key)
        print(
            f"   {'case':<34} {'shapes':<28} {'shuffles':<9} {'rewrites':<24} {'run A->B ms':<16} delta"
        )
        for name, shapes, shuf, rewr, run, delta in rows:
            print(
                f"   {name[:34]:<34} {shapes:<28} {shuf:<9} {rewr[:24]:<24} {run:<16} {delta}"
            )
        failed = [
            arms
            for arms in pairs
            if any(arms.get(a) and arms[a].status == "failed" for a in arms)
        ]
        if failed:
            print(f"   cases with a failed arm: {len(failed)} (see JSON errors)")

    print(f"\n== DECISION DATA (optimize_shuffling, {compared} cases compared)")
    print(f"   shuffles: {shuffles_a} -> {shuffles_b}")
    if technique_counts:
        print(
            "   rewrites by technique:"
            f" {', '.join(f'{n} {k}' for k, n in sorted(technique_counts.items()))}"
        )
    else:
        print("   rewrites by technique: none -- no case matched a pattern")
    if total_a:
        pct = 100.0 * (total_b - total_a) / total_a
        print(
            f"   device runtime total: {total_a:.1f} ms -> {total_b:.1f} ms"
            f" ({pct:+.1f}%) over cases with runtime data"
        )
    print(
        f"   runtime per case: {improved} improved / {unchanged} unchanged /"
        f" {regressed} regressed (±2% noise band)"
    )


def _case_min(res: CaseResult) -> float | None:
    if res.status != "ok" or not res.repeats:
        return None
    return min(r.self_ms for r in res.repeats)


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "median": 0.0, "mean": 0.0, "max": 0.0, "total": 0.0}
    return {
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "max": max(values),
        "total": sum(values),
    }


def _model_summary(results: list[CaseResult]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for res in results:
        counts[res.status] = counts.get(res.status, 0) + 1
    ok = [r for r in results if r.status == "ok"]
    mins = [m for m in (_case_min(r) for r in ok) if m is not None]
    run_mins = [r.runtime_ms_min for r in ok if r.runtime_ms_min is not None]
    with_shuffles = [
        r
        for r in ok
        if r.repeats and any((rep.shuffles_inserted or 0) > 0 for rep in r.repeats)
    ]
    return {
        "model": results[0].model if results else "",
        "yaml": results[0].yaml if results else "",
        "total": len(results),
        "counts": counts,
        "self_ms": _stats(mins),
        "runtime_ms": _stats(run_mins),
        "patterns": _aggregate_patterns(results),
        "pipeline_ms_total": sum(rep.pipeline_ms for r in ok for rep in r.repeats),
        "compile_ms_total": sum(rep.compile_ms for r in ok for rep in r.repeats),
        "cases_with_shuffles": len(with_shuffles),
    }


def _fmt_bytes(nbytes: float) -> str:
    if nbytes >= 1e6:
        return f"{nbytes / 1e6:.1f} MB"
    return f"{nbytes / 1e3:.1f} KB"


def _print_pattern_block(patterns: dict[str, Any], indent: str) -> None:
    """Print aggregate shuffle-pattern counts and traffic."""
    pc = patterns["counts"]
    optimizable = patterns["shuffles"] - pc["other"]
    print(
        f"{indent}EA shuffle patterns ({patterns['cases']} case(s) analyzed,"
        f" {patterns['shuffles']} shuffles):"
    )
    print(
        f"{indent}  dead {pc['dead']} | noop {pc['noop']} | chain {pc['chain']}"
        f" | duplicate {pc['duplicate']} | cast_sinkable {pc['cast_sinkable']}"
        f" | other {pc['other']}"
    )
    if patterns["shuffles"]:
        share = 100.0 * optimizable / patterns["shuffles"]
        bshare = (
            100.0 * patterns["optimizable_bytes"] / patterns["bytes"]
            if patterns["bytes"]
            else 0.0
        )
        print(
            f"{indent}  optimizable shuffles: {optimizable}"
            f" ({share:.0f}%); shuffle traffic {_fmt_bytes(patterns['bytes'])},"
            f" of which {_fmt_bytes(patterns['optimizable_bytes'])}"
            f" ({bshare:.0f}%) matches a pattern"
            " (cast_sinkable halves rather than removes its traffic)"
        )
    if patterns["errors"]:
        print(
            f"{indent}  analysis errors: {len(patterns['errors'])}"
            f" (first: {patterns['errors'][0]})"
        )


def _print_report(
    summaries: list[dict[str, Any]],
    results: list[CaseResult],
    args: argparse.Namespace,
) -> None:
    for summary in summaries:
        counts = summary["counts"]
        print(f"\n== {summary['model']}  ({summary['yaml']})")
        print(
            f"   cases: {summary['total']} total | {counts.get('ok', 0)} compiled"
            f" | {counts.get('skipped_bf16', 0)} skipped (bf16operation)"
            f" | {counts.get('failed', 0)} failed"
            f" | {counts.get('no_pass_event', 0)} no-event"
            f" | {counts.get('missing_op', 0)} missing-op"
        )
        stats = summary["self_ms"]
        print(
            "   insert_ea_shuffle self time, per-case min over"
            f" {args.repeat} repeat(s), ms:"
        )
        print(
            f"     min {stats['min']:.3f}   median {stats['median']:.3f}"
            f"   mean {stats['mean']:.3f}   max {stats['max']:.3f}"
            f"   total {stats['total']:.1f}"
        )
        share = (
            100.0 * stats["total"] / summary["pipeline_ms_total"]
            if summary["pipeline_ms_total"]
            else 0.0
        )
        print(
            f"   CustomPreSchedulingPasses total: {summary['pipeline_ms_total']:.0f}"
            f" ms (insert_ea_shuffle share {share:.1f}%)"
        )
        if args.runtime_iters > 0:
            rstats = summary["runtime_ms"]
            print(
                f"   device runtime, per-case min over {args.runtime_iters}"
                f" timed run(s), ms:"
            )
            print(
                f"     min {rstats['min']:.3f}   median {rstats['median']:.3f}"
                f"   mean {rstats['mean']:.3f}   max {rstats['max']:.3f}"
                f"   total {rstats['total']:.1f}"
            )
        print(
            f"   cases where the pass inserted shuffles:"
            f" {summary['cases_with_shuffles']}/{counts.get('ok', 0)}"
            " (indicator: output_operations > input_operations)"
        )
        patterns = summary.get("patterns")
        if patterns:
            _print_pattern_block(patterns, "   ")
        model_results = [r for r in results if r.model == summary["model"]]
        ranked = sorted(
            (r for r in model_results if _case_min(r) is not None),
            key=_case_min,
            reverse=True,
        )
        if ranked:
            print(f"   slowest cases (top {args.top}):")
            for res in ranked[: args.top]:
                best = min(res.repeats, key=lambda r: r.self_ms)
                shuffles = best.shuffles_inserted
                print(
                    f"     {_case_min(res):9.3f} ms  {res.name}  {res.op}"
                    f"  (ops {best.input_operations}->{best.output_operations},"
                    f" {shuffles} shuffles, {best.event_count} event(s))"
                )

    total_ok = sum(s["counts"].get("ok", 0) for s in summaries)
    if not summaries or not total_ok:
        return
    all_mins = [m for r in results if (m := _case_min(r)) is not None]
    stats = _stats(all_mins)
    pipeline_total = sum(s["pipeline_ms_total"] for s in summaries)
    share = 100.0 * stats["total"] / pipeline_total if pipeline_total else 0.0
    print(f"\n== OVERALL ({len(summaries)} models, {total_ok} compiled cases)")
    print(
        f"   insert_ea_shuffle self time, per-case min over {args.repeat}"
        f" repeat(s), ms:"
    )
    print(
        f"     min {stats['min']:.3f}   median {stats['median']:.3f}"
        f"   mean {stats['mean']:.3f}   max {stats['max']:.3f}"
        f"   total {stats['total']:.1f}"
    )
    print(
        f"   CustomPreSchedulingPasses total: {pipeline_total:.0f} ms"
        f" (insert_ea_shuffle share {share:.1f}%)"
    )
    if args.runtime_iters > 0:
        run_mins = [r.runtime_ms_min for r in results if r.runtime_ms_min is not None]
        rstats = _stats(run_mins)
        print(
            f"   device runtime, per-case min over {args.runtime_iters}"
            f" timed run(s), ms:"
        )
        print(
            f"     min {rstats['min']:.3f}   median {rstats['median']:.3f}"
            f"   mean {rstats['mean']:.3f}   max {rstats['max']:.3f}"
            f"   total {rstats['total']:.1f}"
        )
        if args.disable_pass:
            print(
                "   A/B arm: insert_ea_shuffle was DISABLED for this run; diff"
                " against a run without --disable-pass to see what the"
                " inserted shuffles cost (or save) at runtime."
            )
    if args.analyze_patterns:
        overall = _aggregate_patterns(results)
        if overall:
            print("   EA shuffle patterns, all models combined:")
            _print_pattern_block(overall, "     ")
    failures = [r for r in results if r.status == "failed"]
    if failures:
        print(f"\nfailures ({len(failures)}):")
        for res in failures:
            print(f"   {res.model} {res.name} ({res.op}): {res.error}")
    print(
        "\nnote: a 0-shuffle case still pays the pass's scan of every op"
        " (_mark_mismatched_ea); its self time measures that no-op path."
    )


def _profile_rows(profiler: Any) -> list[list[Any]]:
    import pstats

    stats = pstats.Stats(profiler)
    rows = []
    for key, value in stats.stats.items():
        filename, lineno, funcname = key
        ncalls, tottime, cumtime = value[1], value[2], value[3]
        path = filename.replace("\\", "/")
        if any(needle in path for needle in PROFILE_FILES):
            rows.append([f"{path}:{lineno}", funcname, ncalls, tottime, cumtime])
    return rows


def _print_profile(rows: list[list[Any]], grand_total_tt: float) -> None:
    print("\n== profile: insert_ea_shuffle and its helpers")
    print(
        "cProfile inflates absolute times; the timing-recorder numbers above"
        " stay primary."
    )
    for sort_key, index in (("tottime", 3), ("cumtime", 4)):
        ranked = sorted(rows, key=lambda row: row[index], reverse=True)
        print(f"\n   by {sort_key} (top 25 of {len(rows)} matching rows):")
        print("      ncalls   tottime     cumtime  function")
        for path, funcname, ncalls, tottime, cumtime in ranked[:25]:
            print(
                f"      {ncalls:>7} {tottime:9.3f} {cumtime:11.3f}"
                f"  {funcname}  [{path}]"
            )
    print(f"\n   (unfiltered grand total tottime: {grand_total_tt:.1f} s)")


def _write_json(
    path: Path,
    summaries: list[dict[str, Any]],
    results: list[CaseResult],
    args: argparse.Namespace,
    rt: _Runtime,
    repo_root: Path,
    profile_rows: list[list[Any]] | None,
) -> None:
    payload = {
        "meta": {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "torch_version": rt.torch.__version__,
            "torch_spyre_version": rt.torch_spyre_version,
            "torch_spyre_path": rt.torch_spyre_path,
            "git_sha": _git_sha(repo_root),
            "repo_root": str(repo_root),
            "device": str(rt.device),
            "frontend_only": args.frontend_only,
            "repeat": args.repeat,
            "runtime_iters": args.runtime_iters,
            "disable_pass": args.disable_pass,
            "analyze_patterns": args.analyze_patterns,
            "optimize_shuffling": args.optimize_shuffling,
            "include_bf16": args.include_bf16,
            "models": args.models,
            "filter": args.filter,
        },
        "models": summaries,
        "cases": [
            {
                "model": r.model,
                "yaml": r.yaml,
                "name": r.name,
                "op": r.op,
                "marks": r.marks,
                "status": r.status,
                "error": r.error,
                "arm": r.arm,
                "shapes": r.shapes,
                "rewrites": r.rewrites,
                "shuffles_remaining": r.shuffles_remaining,
                "repeats": [rep.__dict__ for rep in r.repeats],
                "self_ms_min": _case_min(r),
                "runtime_ms_min": r.runtime_ms_min,
                "runtime_ms_median": r.runtime_ms_median,
                "patterns": r.patterns,
            }
            for r in results
        ],
    }
    if profile_rows is not None:
        payload["profile"] = {"rows": profile_rows}
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nresults  : {path}")


def _print_case_list(cases: list[Any], include_bf16: bool) -> None:
    print(f"{'model':<24} {'case':<44} {'op':<40} run?")
    for lc in cases:
        case = lc.case
        marks = _parse_marks(case)
        runnable = (
            "bf16-skip" if "bf16operation" in marks and not include_bf16 else "yes"
        )
        print(
            f"{lc.model:<24} {str(case.get('name', '<unnamed>')):<44}"
            f" {str(case.get('op', '')):<40} {runnable}"
        )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    repo_root = _resolve_repo_root(args.repo_root)
    if args.repeat < 1:
        raise SystemExit("--repeat must be >= 1")
    if args.runtime_iters > 0 and args.frontend_only:
        raise SystemExit(
            "--runtime-iters needs kernel launches; it cannot run"
            " together with --frontend-only"
        )
    if args.analyze_patterns and args.disable_pass:
        raise SystemExit(
            "--analyze-patterns has nothing to classify when the pass is"
            " disabled; drop one of the two flags"
        )
    if args.optimize_shuffling and args.disable_pass:
        raise SystemExit(
            "--optimize-shuffling's baseline arm already runs the inserter"
            " without the optimizer; --disable-pass measures something else"
        )

    # Append, do not insert: an installed torch_spyre (site-packages) must keep
    # winning over this checkout, which may lack a built _C extension. Needed
    # before _load_cases, which imports tests.models.model_cases_loader.
    sys.path.append(str(repo_root))

    # --list-cases needs only the YAML loader (and pyyaml), never torch.
    cases = _load_cases(repo_root, args.models)
    if args.filter:
        cases = [
            lc
            for lc in cases
            if args.filter in str(lc.case.get("name", ""))
            or args.filter in str(lc.case.get("op", ""))
        ]
    if args.list_cases:
        _print_case_list(cases, args.include_bf16)
        return 0
    if not cases:
        raise SystemExit("no cases matched the selected models and --filter")

    # Import-time env vars must be normalized before torch is imported.
    _prepare_env(args.frontend_only)
    rt = _import_runtime(repo_root)
    if args.disable_pass:
        # Must happen before the first compile builds the pass list.
        disabled = _disable_ea_shuffle_pass()
        print(f"pass     : insert_ea_shuffle DISABLED (no-op in place of {disabled})")
    if args.analyze_patterns:
        # Must happen before the first compile builds the pass list.
        wrapped = _install_pattern_analyzer()
        print(f"pass     : insert_ea_shuffle WRAPPED with pattern analysis ({wrapped})")
    _print_diagnostics(rt, args, repo_root)
    runnable = sum(
        1
        for lc in cases
        if args.include_bf16 or "bf16operation" not in _parse_marks(lc.case)
    )
    print(
        f"models   : {len(args.models)} file(s), {len(cases)} cases,"
        f" {runnable} to run"
        f" ({len(cases) - runnable} skipped: bf16)"
        f" x {args.repeat} repeat(s)"
    )

    profiler = None
    if args.profile:
        import cProfile

        profiler = cProfile.Profile()

    results: list[CaseResult] = []
    summaries: list[dict[str, Any]] = []
    out_path = args.out
    if out_path is None and not args.no_out:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = Path(f"bench_ea_shuffle_{stamp}.json")

    t0 = time.perf_counter()
    try:
        # Timing stays on for the whole sweep: stage() checks config.timing at
        # call time, and keeping TORCH_SPYRE_TIMING_OUT unset means the atexit
        # hook writes nothing.
        with rt.config.patch({"timing": True}):
            for idx, lc in enumerate(cases, 1):
                if args.optimize_shuffling:
                    for arm in ("baseline", "optimized"):
                        res = _run_case(lc, rt, args, profiler, arm=arm)
                        results.append(res)
                        _print_progress(idx, len(cases), res, t0)
                else:
                    res = _run_case(lc, rt, args, profiler)
                    results.append(res)
                    _print_progress(idx, len(cases), res, t0)
            if args.dump_recorder is not None:
                written = rt.timing_recorder.dump_and_finalize(str(args.dump_recorder))
                print(f"recorder : {written}")
    except KeyboardInterrupt:
        print("\ninterrupted; writing partial results")
        _write_partial = True
        if not results:
            raise
    else:
        _write_partial = False

    models_seen: list[str] = []
    for res in results:
        if res.model not in models_seen:
            models_seen.append(res.model)
    summaries = [
        _model_summary([r for r in results if r.model == m]) for m in models_seen
    ]
    if args.optimize_shuffling:
        _print_ab_report(results, args)
    else:
        _print_report(summaries, results, args)

    profile_rows = None
    if profiler is not None:
        import pstats

        profile_rows = _profile_rows(profiler)
        _print_profile(profile_rows, pstats.Stats(profiler).total_tt)

    if out_path is not None and results:
        _write_json(out_path, summaries, results, args, rt, repo_root, profile_rows)
    if _write_partial:
        raise KeyboardInterrupt
    return 0


if __name__ == "__main__":
    sys.exit(main())
