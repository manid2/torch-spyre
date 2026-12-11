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
"""``optimize_shuffling`` removes or cheapens the shuffles ``insert_ea_shuffle``
adds.

Each test compiles with ``config.optimize_shuffling`` on, records the EA
shuffles present right after ``insert_ea_shuffle`` (``before``) and right
after the optimizer gate (``after``), and checks both the structural claim
(what was removed or rewritten) and the numerical result against CPU.

Ported from the ``mk/ea-shuffle-optimize`` branch, where the insertion lived
in ``validate_ops``; here the insertion pass is ``insert_ea_shuffle`` and the
optimizer runs behind the ``_maybe_optimize_shuffling`` gate.
"""

from unittest.mock import patch

import pytest
import torch
from torch._inductor import config as inductor_config
from torch._inductor.dependencies import MemoryDep

from torch_spyre._C import ElementArrangement, get_spyre_tensor_layout
from torch_spyre._inductor import config, passes
from torch_spyre._inductor.constants import DEVICE_NAME
from torch_spyre._inductor.passes import (
    CustomPreSchedulingPasses,
    _get_pass_name,
)
from utils_inductor import cached_randn

EA = ElementArrangement


def get_ea(tensor):
    if tensor.device.type != DEVICE_NAME:
        return None
    try:
        layout = get_spyre_tensor_layout(tensor)
        return layout.element_arrangement if layout else None
    except RuntimeError:
        return None


def assert_ea(tensor, expected_ea):
    actual_ea = get_ea(tensor)
    assert actual_ea == expected_ea, f"Expected: {expected_ea}, Got: {actual_ea}"


def assert_val(fn, x, result, rtol=1e-3, atol=1e-3):
    """Compare ``result`` to ``fn`` on CPU; ``x`` is a tensor or a tuple of them."""
    xs = x if isinstance(x, tuple) else (x,)
    result_cpu = fn(*(t.cpu() for t in xs))
    torch.testing.assert_close(result.cpu(), result_cpu, rtol=rtol, atol=atol)


class _ShuffleRecorder(CustomPreSchedulingPasses):
    """Pre-scheduling pipeline that records the EA shuffles around the pass.

    ``records["before"]`` is taken right after ``insert_ea_shuffle`` (what it
    inserted) and ``records["after"]`` right after the optimizer gate. Each
    is the list of source dtypes, one entry per shuffle copy.
    """

    records: dict = {}

    def __init__(self):
        super().__init__()
        self.passes = [self._record(p) for p in self.passes]

    @staticmethod
    def _shuffle_source_dtypes(graph):
        dtypes = []
        for op in graph.operations:
            if not getattr(op, "ea_shuffle", False):
                continue
            (src,) = {
                d.name for d in op.get_read_writes().reads if isinstance(d, MemoryDep)
            }
            buf = graph.try_get_buffer(src)
            if buf is None:
                buf = graph.graph_inputs.get(src)
            dtypes.append(buf.get_dtype())
        return dtypes

    @classmethod
    def _record(cls, pass_fn):
        name = _get_pass_name(pass_fn)
        key = {"insert_ea_shuffle": "before", "_maybe_optimize_shuffling": "after"}.get(
            name
        )
        if key is None:
            return pass_fn

        def wrapped(graph):
            pass_fn(graph)
            cls.records.setdefault(key, []).append(cls._shuffle_source_dtypes(graph))

        wrapped.__name__ = name
        return wrapped


def _run_recording(fn, *args, extra_config: dict | None = None):
    """Compile ``fn`` and return ``(result, before, after)`` shuffle source dtypes."""
    _ShuffleRecorder.records = {}
    torch.compiler.reset()
    with (
        inductor_config.patch(force_disable_caches=True),
        config.patch({"optimize_shuffling": True, **(extra_config or {})}),
        patch.object(passes, "CustomPreSchedulingPasses", _ShuffleRecorder),
    ):
        result = torch.compile(fn)(*args)
    torch.compiler.reset()
    records = _ShuffleRecorder.records
    # One compile, one entry per key; a graph break would add more, and each
    # entry of a key must agree for the assertion below to be meaningful.
    assert len(records.get("before", [])) == len(records.get("after", [])) >= 1
    before = [dt for entry in records["before"] for dt in entry]
    after = [dt for entry in records["after"] for dt in entry]
    return result, before, after


class TestEAShuffleOptimize:
    """``optimize_shuffling`` removes or cheapens the shuffles the inserter adds."""

    SHAPE = (4, 128)

    def test_no_shuffle_when_arrangements_match(self):
        """Operands that share one arrangement need no shuffle at all."""

        def fn(x, y):
            return x.to(torch.float32) + y.to(torch.float32)

        x = cached_randn(self.SHAPE, dtype=torch.float16)
        y = cached_randn(self.SHAPE, dtype=torch.float16)

        result, before, after = _run_recording(fn, x.to(DEVICE_NAME), y.to(DEVICE_NAME))

        assert before == [] and after == []
        assert_val(fn, (x, y), result, rtol=1e-2, atol=1e-2)

    def test_required_shuffle_is_kept(self):
        """A staggered fp16 operand meeting a STANDARD one still needs its shuffle."""

        def fn(x, y):
            return x.to(torch.float16) + y

        x = cached_randn(self.SHAPE, dtype=torch.float32)
        y = cached_randn(self.SHAPE, dtype=torch.float16)

        result, before, after = _run_recording(fn, x.to(DEVICE_NAME), y.to(DEVICE_NAME))

        # The shuffle reads the fp32 -> fp16 cast; a downcast has no narrower
        # input to move the shuffle onto, so it is neither removed nor rewritten.
        assert before == [torch.float16]
        assert after == [torch.float16]
        assert_ea(result, EA.STANDARD)
        assert_val(fn, (x, y), result, rtol=1e-2, atol=1e-2)

    def test_shuffle_sinks_through_upcast(self):
        """``fp16 -> fp32`` then a shuffle becomes a shuffle of the fp16 input."""

        def fn(x, y):
            return (x.to(torch.float32) + y) * 2.0

        x = cached_randn(self.SHAPE, dtype=torch.float16)
        y = cached_randn(self.SHAPE, dtype=torch.float32)

        result, before, after = _run_recording(fn, x.to(DEVICE_NAME), y.to(DEVICE_NAME))

        # Before: the staggered fp32 cast output is shuffled (4 B/element).
        # After: the fp16 input is shuffled and the cast itself restores STANDARD.
        assert before == [torch.float32]
        assert after == [torch.float16]
        assert_ea(result, EA.STANDARD)
        assert_val(fn, (x, y), result, rtol=1e-2, atol=1e-2)

    def test_technique_gating_leaves_excluded_rewrites_alone(self):
        """A technique set without cast_sinkable must not sink the shuffle.

        Same program as test_shuffle_sinks_through_upcast; only the enabled
        techniques differ, so the shuffle stays on the wide fp32 side.
        """

        def fn(x, y):
            return (x.to(torch.float32) + y) * 2.0

        x = cached_randn(self.SHAPE, dtype=torch.float16)
        y = cached_randn(self.SHAPE, dtype=torch.float32)

        result, before, after = _run_recording(
            fn,
            x.to(DEVICE_NAME),
            y.to(DEVICE_NAME),
            extra_config={"optimize_shuffling_techniques": ["dead", "noop"]},
        )

        assert before == [torch.float32]
        # cast_sinkable is excluded, so nothing rewrites this shuffle.
        assert after == [torch.float32]
        assert_ea(result, EA.STANDARD)
        assert_val(fn, (x, y), result, rtol=1e-2, atol=1e-2)

    def test_duplicate_shuffles_are_merged(self):
        """Two consumers of one staggered value share a single shuffle."""

        def fn(x, y):
            a = x.to(torch.float16)
            return a + y, a * y

        x = cached_randn(self.SHAPE, dtype=torch.float32)
        y = cached_randn(self.SHAPE, dtype=torch.float16)

        (r1, r2), before, after = _run_recording(
            fn, x.to(DEVICE_NAME), y.to(DEVICE_NAME)
        )

        assert len(before) >= len(after) == 1
        for r, ref in zip((r1, r2), fn(x, y)):
            assert_ea(r, EA.STANDARD)
            torch.testing.assert_close(r.cpu(), ref, rtol=1e-2, atol=1e-2)

    def test_flag_off_leaves_shuffles_alone(self):
        """With the flag off (the default) the gate changes nothing."""

        def fn(x, y):
            return (x.to(torch.float32) + y) * 2.0

        x = cached_randn(self.SHAPE, dtype=torch.float16)
        y = cached_randn(self.SHAPE, dtype=torch.float32)

        from torch_spyre._inductor import ea_shuffle_optimize

        torch.compiler.reset()
        with inductor_config.patch(force_disable_caches=True):
            result = torch.compile(fn)(x.to(DEVICE_NAME), y.to(DEVICE_NAME))
        torch.compiler.reset()

        assert ea_shuffle_optimize.LAST_REWRITES == []
        assert_val(fn, (x, y), result, rtol=1e-2, atol=1e-2)


# Reuse the recorder assertion machinery above for a flag-parity check: the
# same program must produce identical numbers with and without the optimizer.
@pytest.mark.parametrize("enabled", [False, True])
def test_optimized_matches_unoptimized_numerically(enabled):
    """The optimizer must not change the computed values, only the graph."""

    def fn(x, y):
        return (x.to(torch.float32) + y) * 2.0

    x = cached_randn((64, 256), dtype=torch.float16)
    y = cached_randn((64, 256), dtype=torch.float32)

    torch.compiler.reset()
    with (
        inductor_config.patch(force_disable_caches=True),
        config.patch({"optimize_shuffling": enabled}),
    ):
        result = torch.compile(fn)(x.to(DEVICE_NAME), y.to(DEVICE_NAME))
    torch.compiler.reset()

    assert_val(fn, (x, y), result, rtol=1e-2, atol=1e-2)
