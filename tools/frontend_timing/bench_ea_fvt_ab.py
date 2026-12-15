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
"""FVT subgraph A/B for EA shuffles: real Gemma-4 code patterns, timed.

The model-level companions (``tools/bench_hfadapters_conversion_ab.py``,
``tools/bench_model_conversion_ab.py``) measure whole models, and the per-op
sweep (``bench_ea_shuffle.py``) measures single captured ops -- but the
mixed-EA (case 3.3) patterns of PR #5495 are *composite*: an fp32 upcast of
an activation meeting a full-hidden STANDARD fp32 operand inside one
pointwise op. Single ops cannot form that pattern, and through hf-adapters
the parameter upcasts stay in-graph (case 2b), so neither shows a shuffle.

This bench compiles the multi-op subgraphs of
``tests/inductor/test_moe_gemma4.py`` -- copied from Transformers v5.15.0
Gemma-4-26B-A4B code, on the real shapes -- and measures each with the
mark-time EA-shuffle optimizer off, on, and (as a timing-only diagnostic)
with ``insert_ea_shuffle`` disabled entirely:

- ``--arm baseline``: ``insert_ea_shuffle`` only (optimizer off).
- ``--arm optimized``: baseline plus ``TORCH_SPYRE_OPTIMIZE_SHUFFLING=1``
  (the one gate applies every technique).
- ``--arm noshuffle``: ``insert_ea_shuffle`` replaced by a name-preserving
  no-op. TIMING ONLY: without the shuffles the mixed-EA operands read
  mismatched element orders, so values are wrong; the arm isolates what the
  inserted shuffles cost at runtime.

Per case the bench reports: shuffles inserted and optimizer rewrites (from
``ea_shuffle_optimize.LAST_STATS`` / ``LAST_REWRITES``), max-abs difference
against the CPU eager reference (skipped for ``noshuffle``), and the runtime
of ``--iters`` timed invocations, each between ``torch_spyre.streams``
synchronizations (min and median).

Subgraphs (all builders and shapes come from the FVT test module):

- ``rms_norm_plain``: ``_rms_norm(x)`` -- the case-3.1 control (broadcast
  mean; expected 0 shuffles).
- ``rms_norm_weight``: ``_rms_norm(x, w)`` -- the Gemma norm scale pattern
  ``out * weight.float()``.
- ``attention_sliding`` / ``attention_full``: ``_gemma4_attention`` with
  Q/K/V RMS norms and RoPE (sliding: head_dim 256, full: head_dim 512,
  proportional RoPE, V from k_proj).
- ``router``: ``_gemma4_router`` -- the Gemma4TextRouter of the sparse-MoE
  RFC (#5979): fp32 softmax/topk routing weights times a gathered bf16
  per-expert scale.
- ``hf_moe``: ``_hf_moe`` -- the grouped-mm expert path of #5979 (sort,
  gather, histc/cumsum offsets, grouped_mm, fp32 combine).
- ``dense_mlp``: the dense-MLP control (no fp32 mixing expected).

``_T12`` cases run the 12-token prefill shape, ``_T1`` the decode-step shape
(attention decodes read a 12-token KV cache).

Usage (pod, dev-env sourced, a venv with the runtime stack):

    python3 tools/frontend_timing/bench_ea_fvt_ab.py --arm baseline \\
        --out /tmp/fvt_base.json
    python3 tools/frontend_timing/bench_ea_fvt_ab.py --arm optimized \
        --out /tmp/fvt_opt.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FVT subgraph A/B for EA shuffles on real Gemma-4 code patterns."
    )
    parser.add_argument(
        "--arm",
        choices=("baseline", "optimized", "noshuffle"),
        required=True,
        help="baseline: insert_ea_shuffle only; optimized: baseline plus the"
        " mark-time optimizer; noshuffle: pass disabled (timing-only"
        " diagnostic, values wrong)",
    )
    parser.add_argument(
        "--cases",
        default=None,
        help="comma-separated substring filter over case names",
        metavar="SUBSTR,...",
    )
    parser.add_argument(
        "--iters", type=int, default=50, help="timed invocations (default 50)"
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="torch-spyre checkout root (default: %(default)s)",
    )
    parser.add_argument("--out", type=Path, required=True, help="JSON results")
    return parser.parse_args(argv)


def _prepare_env(args: argparse.Namespace) -> None:
    """Normalize import-time-read env vars before any torch import."""
    changes = []

    def set_var(name: str, value: str) -> None:
        if os.environ.get(name) != value:
            os.environ[name] = value
            changes.append(f"{name}={value}")

    def drop_var(name: str) -> None:
        if name in os.environ:
            del os.environ[name]
            changes.append(f"-{name}")

    set_var("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")
    set_var("TORCHINDUCTOR_COMPILE_THREADS", "1")
    drop_var("TORCH_SPYRE_OPTIMIZE_SHUFFLING")
    if args.arm == "optimized":
        os.environ["TORCH_SPYRE_OPTIMIZE_SHUFFLING"] = "1"
        changes.append("TORCH_SPYRE_OPTIMIZE_SHUFFLING=1")
    print(f"env     : {' '.join(changes)}")


def _load_fvt_module(repo_root: Path) -> Any:
    """Import tests/inductor/test_moe_gemma4.py as a module (not a test)."""
    path = repo_root / "tests" / "inductor" / "test_moe_gemma4.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("fvt_gemma4_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def _disable_ea_shuffle_pass() -> None:
    """Replace insert_ea_shuffle with a name-preserving no-op (noshuffle)."""
    from torch_spyre._inductor import passes as spyre_passes

    original = spyre_passes.insert_ea_shuffle

    def _disabled(graph: Any) -> None:
        return None

    _disabled.__name__ = original.__name__
    _disabled.__doc__ = "no-op stand-in for insert_ea_shuffle (timing only)"
    spyre_passes.insert_ea_shuffle = _disabled


def _attention_sliding_call(h, c, s, pk, pv, *w):
    # Distinct code object from _attention_full_call: the second compile of
    # one code object with different head dims turns automatic dynamic on,
    # and the full-attention lowering hits a symbolic Relational bug there.
    return _FVT._gemma4_attention(h, c, s, *w, pk, pv)


def _attention_full_call(h, c, s, pk, pv, *w):
    return _FVT._gemma4_attention(h, c, s, *w, pk, pv)


#: The imported FVT test module (set by _load_fvt_module; the attention
#: wrappers above resolve it at call time, after the bench imports it).
_FVT: Any = None


def _build_cases(fvt: Any) -> dict[str, Callable[[], tuple[Callable, tuple]]]:
    """name -> zero-arg builder returning (fn, cpu_args)."""

    def norm_case(name: str, weighted: bool) -> Callable:
        def build() -> tuple[Callable, tuple]:
            fvt._seed()
            x = torch.randn(
                fvt.PREFILL_T if name.endswith("T12") else 1,
                fvt.HIDDEN,
                dtype=torch.bfloat16,
            )
            args = (
                (x, fvt._norm_weights(fvt.SEED + 42, fvt.HIDDEN, 1)[0])
                if weighted
                else (x,)
            )
            return fvt._rms_norm, args

        return build

    def attention_case(kind: str, t_name: str) -> Callable:
        def build() -> tuple[Callable, tuple]:
            t = fvt.PREFILL_T if t_name == "T12" else fvt.DECODE_T
            x, cos, sin, past_k, past_v = fvt._attention_inputs(kind, t)
            weights = fvt._attention_weights(kind)
            # The test suite's argument shape (test_G4_AT_001/002), with a
            # distinct code object per attention kind (see the wrappers).
            fn = _attention_sliding_call if kind == "sliding" else _attention_full_call
            return fn, (x, cos, sin, past_k, past_v, *weights)

        return build

    def router_case(t_name: str) -> Callable:
        def build() -> tuple[Callable, tuple]:
            fvt._seed()
            t = fvt.PREFILL_T if t_name == "T12" else fvt.DECODE_T
            hidden = torch.randn(t, fvt.HIDDEN, dtype=torch.bfloat16)
            scale, proj, per_expert_scale = fvt._router_params()
            # ids=None routes through topk, whose fp32 ids cannot index
            # per_expert_scale when compiled (strict xfail #5847); the
            # explicit-ids gather path is the compiled-supported one and the
            # shape the sparse-MoE RFC (#5979) precomputes routing for.
            ids = fvt._deterministic_all_experts(t)

            def fn(hidden, scale, proj, per_expert_scale, ids):
                return fvt._gemma4_router(
                    hidden, scale, proj, per_expert_scale, ids=ids
                )

            return fn, (hidden, scale, proj, per_expert_scale, ids)

        return build

    def hf_moe_case() -> Callable:
        def build() -> tuple[Callable, tuple]:
            fvt._seed()
            t = fvt.ALL_EXPERTS_T
            hidden = torch.randn(t, fvt.HIDDEN, dtype=torch.bfloat16)
            weights, ids = fvt._routing_weights(fvt._router_logits(t))
            gate_up, down = fvt._expert_bank_3d()
            return fvt._hf_moe, (hidden, weights, ids, gate_up, down)

        return build

    def dense_mlp_case() -> Callable:
        def build() -> tuple[Callable, tuple]:
            fvt._seed()
            x = torch.randn(fvt.PREFILL_T, fvt.HIDDEN, dtype=torch.bfloat16)
            return fvt._dense_mlp, (x, *fvt._dense_mlp_weights())

        return build

    cases: dict[str, Callable[[], tuple[Callable, tuple]]] = {}
    for t_name in ("T12", "T1"):
        cases[f"rms_norm_plain_{t_name}"] = norm_case(
            f"rms_norm_plain_{t_name}", weighted=False
        )
        cases[f"rms_norm_weight_{t_name}"] = norm_case(
            f"rms_norm_weight_{t_name}", weighted=True
        )
        cases[f"attention_sliding_{t_name}"] = attention_case("sliding", t_name)
        cases[f"attention_full_{t_name}"] = attention_case("full", t_name)
        cases[f"router_{t_name}"] = router_case(t_name)
    cases["hf_moe_T16"] = hf_moe_case()
    cases["dense_mlp_T12"] = dense_mlp_case()
    return cases


def _max_abs(a: Any, b: Any) -> float:
    if isinstance(a, tuple):
        return max(_max_abs(x, y) for x, y in zip(a, b))
    return (a.float().cpu() - b.float().cpu()).abs().max().item()


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _prepare_env(args)

    # Imported after _prepare_env (import-time-read env vars are normalized),
    # and bound as a module global: the case-builder closures reference it.
    global torch  # noqa: F811 -- assigned below, read by _build_cases
    import torch
    from torch_spyre._inductor import ea_shuffle_optimize
    from torch_spyre.constants import DEVICE_NAME
    from torch_spyre.streams import synchronize

    torch.manual_seed(0)
    if args.arm == "noshuffle":
        _disable_ea_shuffle_pass()
        print("patch   : insert_ea_shuffle disabled (timing-only arm)")

    fvt = _load_fvt_module(args.repo_root)
    global _FVT
    _FVT = fvt
    cases = _build_cases(fvt)
    if args.cases:
        keep = [s.strip() for s in args.cases.split(",") if s.strip()]
        cases = {n: b for n, b in cases.items() if any(s in n for s in keep)}
        if not cases:
            raise SystemExit(f"--cases {args.cases} matched nothing")

    device = torch.device(DEVICE_NAME)
    results = []
    for name, build in cases.items():
        try:
            fn, args_cpu = build()
            reference = fn(*args_cpu) if args.arm != "noshuffle" else None
            dev_args = [
                a.to(device) if isinstance(a, torch.Tensor) else a for a in args_cpu
            ]
            ea_shuffle_optimize.LAST_REWRITES.clear()
            ea_shuffle_optimize.LAST_STATS.clear()
            compiled = torch.compile(fn)
            out = compiled(*dev_args)  # triggers the compile
            stats = dict(ea_shuffle_optimize.LAST_STATS)
            rewrites = list(ea_shuffle_optimize.LAST_REWRITES)
            max_abs = None if reference is None else _max_abs(out, reference)
            synchronize()
            times = []
            for _ in range(args.iters):
                synchronize()
                t0 = time.perf_counter()
                compiled(*dev_args)
                synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
            times.sort()
            rec = {
                "case": name,
                # "remaining" counts the graph's ea_shuffle ops after
                # insertion, correct in every arm.
                "shuffles": stats.get("remaining", 0),
                "stats": stats,
                "rewrites": rewrites,
                "rewrite_count": len(rewrites),
                "max_abs_vs_cpu_eager": max_abs,
                "iters": args.iters,
                "ms_min": times[0],
                "ms_median": times[len(times) // 2],
            }
        except Exception as exc:  # noqa: BLE001 -- record, keep sweeping
            # A case that cannot compile today (known open issues, e.g. the
            # grouped-mm inverse permute) is recorded, not fatal: the sweep
            # continues so the other cases still get measured.
            rec = {"case": name, "error": f"{type(exc).__name__}: {exc}"}
            results.append(rec)
            err = f"{type(exc).__name__}: {exc}"[:100]
            print(f"{name:28s} ERROR {err}")
            continue
        results.append(rec)
        print(
            f"{name:28s} shuffles={rec['shuffles']:3d}"
            f" wanted={stats.get('wanted', 0):3d}"
            f" rewrites={rec['rewrite_count']:3d}"
            f" max_abs={max_abs if max_abs is not None else float('nan'):.4f}"
            f" ms[min/med]={rec['ms_min']:.3f}/{rec['ms_median']:.3f}"
        )
        del compiled, out, dev_args

    payload = {
        "arm": args.arm,
        "iters": args.iters,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cases": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote   : {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
