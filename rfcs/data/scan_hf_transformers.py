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
"""Scan huggingface/transformers modeling files for mixed-EA (case 3.3)
candidate patterns.

Supporting script for ``rfcs/ea-shuffle-optimizations.md``. Case 3.3 fires on
Spyre when a pointwise op mixes:

  - a staggered operand: the fp32 output of an fp16/bf16 upcast of a
    full-hidden *activation* (``DtypeOpTable.ea_map`` stamps DL16_TO_FP32), and
  - a full-hidden STANDARD fp32 operand: typically a *parameter-derived* fp32
    tensor (``weight.float()``, ``1.0 + weight.float()``) that the serving
    stack materializes as STANDARD fp32 (constant-folded, precomputed, or
    already fp32).

Broadcast operands (size-1 on the hidden/stick axis, e.g. an RMSNorm mean)
resolve as case 3.1 and never shuffle. So the source-level signature is: an
fp32 upcast of an activation meeting a parameter-derived full-hidden fp32
tensor in a pointwise op.

Usage (against a local checkout of huggingface/transformers):

    python3 rfcs/data/scan_hf_transformers.py /path/to/transformers

Writes the per-family hit table as JSON to stdout and a summary to stderr.
Scan pinned for the RFC: huggingface/transformers @ cb7c779c
(5.28.0.dev0, 2026-12-14).
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import regex as re

# (pattern-name, regex, strength, description)
PATTERNS = [
    (
        "gemma_scale",
        re.compile(
            r"1(?:\.0)?\s*\+\s*self\.weight\.float\(\)"
            r"|self\.weight\.float\(\)\s*\+\s*1(?:\.0)?"
        ),
        "strong",
        "Gemma-style `(1 + weight.float())` full-hidden fp32 scale"
        " meeting an upcast activation",
    ),
    (
        "norm_weight_float",
        re.compile(
            r"\*\s*(?:self\.)?weight\.float\(\)|(?:self\.)?weight\.float\(\)\s*\*"
        ),
        "strong",
        "multiply by full-hidden `weight.float()` (parameter upcast, folded"
        " to STANDARD fp32)",
    ),
    (
        "param_float_operand",
        re.compile(
            r"[\*+]\s*(?:self\.)?(?:weight|bias|gate|scale)\.float\(\)"
            r"|(?:self\.)?(?:weight|bias|gate|scale)\.float\(\)\s*[\*+]"
        ),
        "medium",
        "pointwise with another parameter-derived fp32 operand",
    ),
    (
        "qk_norm_upcast",
        re.compile(
            r"(?:q|k|query|key|query_states|key_states|hidden_states)\.float\(\)"
        ),
        "medium",
        "fp32 upcast of an attention/hidden activation (QK-norm, score upcast)",
    ),
    (
        "act_upcast",
        re.compile(
            r"(?:x|hidden_states|residual|input|v|out|output|attn|emb|"
            r"inputs_embeds)\.float\(\)"
        ),
        "weak",
        "generic `.float()` upcast of an activation",
    ),
    (
        "rope_fp32_mul",
        re.compile(r"(?:q|k|cos|sin)\s*\*\s*(?:cos|sin)|(?:cos|sin)\s*\*\s*(?:q|k)"),
        "weak",
        "rotary cos/sin multiply (fp32 tables vs fp16 q/k, dtype-dependent)",
    ),
]

# Norm classes: the strongest carriers are norm layers whose forward keeps
# fp32 math and multiplies by a full-hidden parameter scale.
NORM_CLASS = re.compile(r"class\s+\w*(?:RMSNorm|LayerNorm|Norm)\b")


def scan_file(path: Path):
    """Return pattern hits (name -> line numbers) for one modeling file."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    hits = defaultdict(list)
    for name, rx, _, _ in PATTERNS:
        for m in rx.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            hits[name].append(line)
    if not hits:
        return None
    # whether the file defines a norm class (weights the norm patterns)
    has_norm_class = bool(NORM_CLASS.search(text))
    return {"hits": dict(hits), "norm_class": has_norm_class}


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/hf-transformers-scan")
    models = root / "src" / "transformers" / "models"
    results = {}
    for path in sorted(models.glob("*/modeling_*.py")):
        family = path.parent.name
        r = scan_file(path)
        if r:
            results[family] = {"file": path.name, **r}
    out = {
        "pattern_definitions": [
            {"name": n, "strength": s, "description": d} for n, _, s, d in PATTERNS
        ],
        "families": results,
    }
    json.dump(out, sys.stdout, indent=1)
    print(f"\n{len(results)} families with hits", file=sys.stderr)
    strong = {
        f: r
        for f, r in results.items()
        if r["hits"].get("gemma_scale") or r["hits"].get("norm_weight_float")
    }
    print(f"{len(strong)} families with STRONG patterns:", file=sys.stderr)
    for f in sorted(strong):
        kinds = ",".join(sorted(strong[f]["hits"]))
        print(f"  {f}: {kinds}", file=sys.stderr)


if __name__ == "__main__":
    main()
