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
"""Context-length sweep of the conversion A/B: CPU-fallback vs on-device
FP16<->FP32 conversions, one model end to end through spyre-inference (vLLM).

Drives ``tools/bench_model_conversion_ab.py`` once per (context, arm)
combination as a separate subprocess -- the Spyre device is exclusive per
process and the cpu arm's conversion patch must be installed before the model
loads, so the arms cannot share a process. Batch size 1 throughout: one
prompt, ``max_num_seqs=1`` -- this measures single-request serving metrics
(TTFT, TPOT, latency, throughput) by prompt context length.

Per context length C the subprocess is invoked with ``--prompt-tokens C``,
``--max-model-len C + decode_tokens + 64`` of headroom and
``--max-num-batched-tokens max(C, 2048)`` so the whole prompt prefills in one
chunk (chunked prefill would measure the chunking, not the conversions);
override with ``--max-num-batched-tokens`` if a platform limit requires it.

Each combination writes ``<out-dir>/<arm>_<ctx>.json`` (the bench's results)
and ``<out-dir>/<arm>_<ctx>.log`` (its full stdout). A combination that fails
is recorded and the sweep continues -- an unattended run is not lost because
one context length exceeded a limit. After the sweep (or with
``--collate-only``, which rebuilds the summary from existing JSONs -- also the
resume path after a dead run) the per-metric tables are printed and written to
``<out-dir>/summary.md``: one ``Context | CPU | Spyre | speedup`` table per
metric (throughput, latency, TTFT, TPOT), plus a per-run status table.

Usage (on a pod with a Spyre device, dev-env sourced, and a venv that has
vllm and torch_spyre importable):

    python3 tools/bench_model_conversion_context_ab.py --out-dir /tmp/sweep
    python3 tools/bench_model_conversion_context_ab.py --out-dir /tmp/sweep \\
        --collate-only
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

_BENCH = Path(__file__).resolve().parent / "bench_model_conversion_ab.py"

_DEFAULT_CONTEXTS = (64, 2048, 4096, 8192, 32768)


def _parse_ints(value: str) -> list[int]:
    items = [int(v.strip()) for v in value.split(",") if v.strip()]
    if not items or any(v <= 0 for v in items):
        raise argparse.ArgumentTypeError(f"invalid context list: {value!r}")
    return items


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Context-length sweep of the conversion A/B (B=1) through"
        " spyre-inference: CPU-fallback vs on-device FP16<->FP32 conversions."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ibm-granite/granite-3.3-8b-instruct",
        help="HF model id or path (default: %(default)s)",
    )
    parser.add_argument(
        "--contexts",
        type=_parse_ints,
        default=list(_DEFAULT_CONTEXTS),
        help="comma-separated prompt context lengths in tokens"
        f" (default: {list(_DEFAULT_CONTEXTS)})",
    )
    parser.add_argument(
        "--arms",
        type=str,
        default="device,cpu",
        help="arms to run, in order (default: %(default)s); each arm is a"
        " separate subprocess of bench_model_conversion_ab.py",
    )
    parser.add_argument(
        "--decode-tokens",
        type=int,
        default=128,
        help="max tokens per prompt in each run's prefill+decode phase"
        " (default: %(default)s)",
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=None,
        help="override the per-context default of max(context, 2048)"
        " (e.g. to force chunked prefill under a platform limit)",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="interpreter for the bench subprocesses (default: the one"
        " running this driver)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="directory for per-run JSON/log files and summary.md",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the subprocess commands without running anything",
    )
    parser.add_argument(
        "--collate-only",
        action="store_true",
        help="do not run anything; rebuild summary.md from the JSONs"
        " already in --out-dir",
    )
    return parser.parse_args(argv)


def _bench_command(
    args: argparse.Namespace, arm: str, ctx: int, out_json: Path
) -> list[str]:
    """The subprocess argv for one (arm, context) combination, B=1."""
    batched = args.max_num_batched_tokens or max(ctx, 2048)
    model_len = ctx + args.decode_tokens + 64
    return [
        args.python,
        str(_BENCH),
        "--arm",
        arm,
        "--model",
        args.model,
        "--num-prompts",
        "1",
        "--max-num-seqs",
        "1",
        "--prompt-tokens",
        str(ctx),
        "--decode-tokens",
        str(args.decode_tokens),
        "--max-model-len",
        str(model_len),
        "--max-num-batched-tokens",
        str(batched),
        "--out",
        str(out_json),
    ]


def _run_sweep(args: argparse.Namespace) -> None:
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ctx in args.contexts:
        # Arms of one context run back to back (device first), so the A/B
        # pair sees the machine in the same state.
        for arm in arms:
            stem = args.out_dir / f"{arm}_{ctx}"
            cmd = _bench_command(args, arm, ctx, stem.with_suffix(".json"))
            print(f"[{arm} {ctx}] " + " ".join(cmd), flush=True)
            if args.dry_run:
                continue
            with stem.with_suffix(".log").open("w") as log:
                code = subprocess.run(
                    cmd, stdout=log, stderr=subprocess.STDOUT
                ).returncode
            status = "ok" if code == 0 else f"FAILED (exit {code}, see {stem}.log)"
            print(f"[{arm} {ctx}] {status}", flush=True)
    if args.dry_run:
        print("dry run: nothing executed")


def _fmt_secs(value: float | None) -> str:
    return f"{value:.2f} s" if value is not None else "-"


def _fmt_ms(value: float | None) -> str:
    return f"{value * 1000:.0f} ms" if value is not None else "-"


def _fmt_rate(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "-"


#: (title, JSON key, formatter, higher-is-better). The speedup column is
#: always "device arm relative to cpu arm", >1 meaning the on-device
#: conversions improved the metric.
_METRICS: list[tuple[str, str, Callable[[Any], str], bool]] = [
    ("Throughput (tokens/sec, decode)", "decode_tokens_per_s", _fmt_rate, True),
    ("Latency (end-to-end request)", "latency_s", _fmt_secs, False),
    ("TTFT (time to first token)", "ttft_s", _fmt_secs, False),
    ("TPOT (time per output token)", "tpot_s", _fmt_ms, False),
]


def _collate(args: argparse.Namespace) -> int:
    """Rebuild and print summary.md from the per-run JSONs; returns the
    number of combinations whose JSON is missing."""
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    lines: list[str] = [
        "# Conversion A/B by context length (B=1, spyre-inference)",
        "",
        f"- model: `{args.model}`",
        f"- contexts: {args.contexts} tokens (approximate prompt lengths)",
        f"- decode budget: {args.decode_tokens} tokens/prompt",
        f"- arms: {arms} (`cpu` = fp16/bf16 <-> fp32 conversions fall back"
        " to the host; `device` = on-device conversions)",
        f"- generated: {datetime.now(timezone.utc).isoformat()}",
        "",
    ]

    missing = 0
    runs: dict[tuple[str, int], dict[str, Any] | None] = {}
    for ctx in args.contexts:
        for arm in arms:
            path = (args.out_dir / f"{arm}_{ctx}").with_suffix(".json")
            if path.exists():
                runs[(arm, ctx)] = json.loads(path.read_text())
            else:
                runs[(arm, ctx)] = None
                missing += 1

    for title, key, fmt, higher_is_better in _METRICS:
        lines += [
            f"## {title}",
            "",
            "| Context | CPU | Spyre | Speedup |",
            "|---|---:|---:|---:|",
        ]
        for ctx in args.contexts:
            cpu = runs.get(("cpu", ctx))
            dev = runs.get(("device", ctx))
            cpu_v = (cpu or {}).get(key)
            dev_v = (dev or {}).get(key)
            speedup = "-"
            if cpu_v and dev_v:
                ratio = dev_v / cpu_v if higher_is_better else cpu_v / dev_v
                speedup = f"{ratio:.2f}x"
            if ctx == _DEFAULT_CONTEXTS[0]:
                label = "Short"
            elif ctx >= 1024 and ctx % 1024 == 0:
                label = f"{ctx // 1024}K"
            else:
                label = str(ctx)
            lines.append(
                f"| {label} ({ctx}) | {fmt(cpu_v)} | {fmt(dev_v)} | {speedup} |"
            )
        lines.append("")

    lines += [
        "## Per-run status",
        "",
        "| Context | Arm | FallbackWarnings | Generated tokens | Build s | Log |",
        "|---|---|---:|---:|---:|---|",
    ]
    for ctx in args.contexts:
        for arm in arms:
            run = runs.get((arm, ctx))
            log = f"{arm}_{ctx}.log"
            if run is None:
                lines.append(f"| {ctx} | {arm} | MISSING | - | - | {log} |")
                continue
            lines.append(
                f"| {ctx} | {arm} | {run.get('fallback_warnings', '-')} |"
                f" {run.get('generated_tokens', '-')} |"
                f" {run.get('build_s', 0):.0f} | {log} |"
            )
    lines.append("")

    summary = args.out_dir / "summary.md"
    summary.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nresults  : {summary}")
    return missing


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.collate_only:
        _run_sweep(args)
        if args.dry_run:
            return 0
    missing = _collate(args)
    if missing:
        print(f"warning  : {missing} run(s) missing JSONs; summary has gaps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
