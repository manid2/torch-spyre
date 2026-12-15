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
"""Collate the EA-shuffle sweep JSONs (tools/bench_model_conversion_ab.py
output, one per (arm, context)) into report tables.

Usage: python3 ea_shuffle_collate.py /path/to/sweep_dir [--baseline device]

Prints, per context: prefill/decode/latency/throughput/TPOT per arm with
speedup vs the baseline arm, plus the per-arm EA instrumentation summary
(shuffles inserted/remaining, rewrites by technique, shuffled bytes) and a
per-shape breakdown of the shuffles each graph inserted.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ARM_ORDER = [
    "device",
    "device2",
    "opt_dead",
    "opt_noop",
    "opt_chain",
    "opt_duplicate",
    "opt_cast_sinkable",
    "opt_all",
    "opt_all2",
]


def load_runs(directory: Path) -> dict[tuple[str, int], dict]:
    runs = {}
    for path in sorted(directory.glob("*.json")):
        if path.name in ("summary.json",):
            continue
        stem = path.stem  # e.g. opt_cast_sinkable_8192
        arm, _, ctx = stem.rpartition("_")
        try:
            runs[(arm, int(ctx))] = json.loads(path.read_text())
        except (ValueError, json.JSONDecodeError):
            continue
    return runs


def fmt_speedup(base: float | None, arm: float | None, lower_better: bool) -> str:
    if not base or not arm:
        return "-"
    ratio = base / arm if lower_better else arm / base
    return f"{ratio:.2f}x"


def metric_tables(runs: dict, baseline: str) -> str:
    contexts = sorted({ctx for (_, ctx) in runs})
    metrics = [
        ("Prefill / TTFT (s)", "prefill_s", True),
        ("Decode stage (s)", "decode_s", True),
        ("End-to-end latency (s)", "latency_s", True),
        ("Throughput (tok/s decode)", "decode_tokens_per_s", False),
        ("TPOT (ms)", "tpot_s", True),
    ]
    out = []
    arms = [a for a in ARM_ORDER if any((a, c) in runs for c in contexts)]
    arms += sorted({a for (a, c) in runs if a not in ARM_ORDER and c in contexts})
    for title, key, lower_better in metrics:
        out += [
            f"### {title}",
            "",
            "| Arm | "
            + " | ".join(
                f"{ctx // 1024}K" if ctx % 1024 == 0 else str(ctx) for ctx in contexts
            )
            + " |",
            "|---|" + "---:|" * len(contexts),
        ]
        for arm in arms:
            cells = []
            for ctx in contexts:
                run = runs.get((arm, ctx))
                base = runs.get((baseline, ctx))
                if run is None:
                    cells.append("-")
                    continue
                v = run.get(key)
                cell = f"{v:.2f}" if v is not None else "-"
                if arm != baseline and base and base.get(key):
                    cell += f" ({fmt_speedup(base.get(key), v, lower_better)})"
                cells.append(cell)
            out.append(f"| {arm} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def ea_tables(runs: dict) -> str:
    contexts = sorted({ctx for (_, ctx) in runs})
    out = ["### EA instrumentation (per arm)", ""]
    out += [
        "| Arm | Context | Compiles | Shuffles inserted | Rewrites (by technique) | Remaining | Rewrite bytes |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for (arm, ctx), run in sorted(
        runs.items(),
        key=lambda kv: (
            kv[0][1],
            ARM_ORDER.index(kv[0][0]) if kv[0][0] in ARM_ORDER else 99,
        ),
    ):
        ea = run.get("ea", {})
        rw = ea.get("rewrites_by_technique") or {}
        rw_s = ", ".join(f"{k}={v}" for k, v in sorted(rw.items())) or "-"
        out.append(
            f"| {arm} | {ctx} | {ea.get('compiles', '-')} |"
            f" {ea.get('shuffles_inserted', '-')} | {rw_s} |"
            f" {ea.get('shuffles_remaining', '-')} |"
            f" {ea.get('rewrite_bytes', 0) / 1e6:.1f} MB |"
        )
    out.append("")
    # Per-shape shuffle breakdown from the baseline arms: which model blocks
    # the shuffles live in (by graph inputs + shuffle size/dtype/EA).
    out += [
        "### Shuffle census (baseline arm, per compile graph)",
        "",
        "| Context | Graph inputs (shapes) | Shuffles | Shapes (dtype, EA -> size) |",
        "|---|---|---:|---|",
    ]
    for ctx in contexts:
        run = runs.get(("device", ctx))
        if not run:
            continue
        for rec in run.get("ea", {}).get("per_compile", []):
            shufs = rec.get("shuffles", [])
            if not shufs:
                continue
            inputs = "; ".join(
                f"{n}{'/' + 'x'.join(map(str, s)) if s else ''}"
                for n, s, _ in rec["inputs"][:6]
            )
            census = Counter(
                (s.get("dtype"), s.get("ea"), tuple(s.get("size") or [])) for s in shufs
            )
            census_s = "<br>".join(
                f"{c}x {dt} {ea} {list(size)}"
                for (dt, ea, size), c in sorted(census.items(), key=str)
            )
            out.append(f"| {ctx} | {inputs} | {len(shufs)} | {census_s} |")
    out.append("")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dir", type=Path)
    parser.add_argument("--baseline", default="device")
    args = parser.parse_args()
    runs = load_runs(args.dir)
    if not runs:
        print(f"no runs found in {args.dir}")
        return 1
    print(metric_tables(runs, args.baseline))
    print(ea_tables(runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
