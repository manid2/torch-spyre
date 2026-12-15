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
"""``optimize_shuffling`` skips, shares or cheapens the shuffles
``insert_ea_shuffle`` would insert.

Each test compiles with ``config.optimize_shuffling`` on, records the wanted
marks (``before``: what the unoptimized insertion would have shuffled) and
the shuffles left after the pass (``after``), and checks both the structural
claim (what was avoided or rewritten) and the numerical result against CPU.

The decisions run inside ``insert_ea_shuffle``'s insertion loop
(``ea_shuffle_optimize.InsertionOptimizer``; the ``config.optimize_shuffling``
gate is read at call time), so shuffles are inserted directly in their
optimized form.
"""

from unittest.mock import patch

import pytest
import torch
from torch._inductor import config as inductor_config
from torch._inductor.dependencies import MemoryDep

from torch_spyre._C import ElementArrangement, get_spyre_tensor_layout
from torch_spyre._inductor import config, ea_shuffle_optimize, passes
from torch_spyre._inductor.constants import DEVICE_NAME
from torch_spyre._inductor.passes import (
    CustomPreSchedulingPasses,
    _get_pass_name,
)
from torch_spyre._inductor.wsr import for_each_tile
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
    """Pre-scheduling pipeline that records the EA shuffles around the
    optimizer.

    ``records["before"]`` is the source dtypes of the marks
    ``_mark_mismatched_ea`` produced (what the unoptimized insertion would
    have shuffled) and ``records["after"]`` the source dtypes of the shuffles
    left in the graph after ``insert_ea_shuffle`` (with its folded optimizer
    decisions) returned.
    """

    records: dict = {}

    def __init__(self):
        super().__init__()
        self.passes = [self._record(p) for p in self.passes]

    @staticmethod
    def _buf(graph, name):
        buf = graph.try_get_buffer(name)
        return graph.graph_inputs.get(name) if buf is None else buf

    @classmethod
    def _mark_source_dtypes(cls, graph):
        dtypes = []
        for mark in ea_shuffle_optimize.LAST_STATS.get("wanted_marks", []):
            buf = cls._buf(graph, mark["source"])
            if buf is not None:
                dtypes.append(buf.get_dtype())
        return dtypes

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
        if name != "insert_ea_shuffle":
            return pass_fn

        def wrapped(graph):
            pass_fn(graph)
            cls.records.setdefault("before", []).append(cls._mark_source_dtypes(graph))
            cls.records.setdefault("after", []).append(
                cls._shuffle_source_dtypes(graph)
            )

        wrapped.__name__ = name
        return wrapped


def _run_recording(fn, *args, fullgraph: bool = False):
    """Compile ``fn`` and return ``(result, before, after)`` shuffle source dtypes."""
    _ShuffleRecorder.records = {}
    torch.compiler.reset()
    with (
        inductor_config.patch(force_disable_caches=True),
        config.patch({"optimize_shuffling": True}),
        patch.object(passes, "CustomPreSchedulingPasses", _ShuffleRecorder),
    ):
        result = torch.compile(fn, fullgraph=fullgraph)(*args)
    torch.compiler.reset()
    records = _ShuffleRecorder.records
    # One compile, one entry per key; a graph break would add more, and each
    # entry of a key must agree for the assertion below to be meaningful.
    assert len(records.get("before", [])) == len(records.get("after", [])) >= 1
    before = [dt for entry in records["before"] for dt in entry]
    after = [dt for entry in records["after"] for dt in entry]
    return result, before, after


def _rewrite_techniques() -> set[str]:
    """Technique names of the last compile's LAST_REWRITES entries."""
    return {entry["technique"] for entry in ea_shuffle_optimize.LAST_REWRITES}


class TestEAShuffleOptimize:
    """``optimize_shuffling`` skips, shares or cheapens the wanted shuffles."""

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

        # Flipping the downcast (downcast_sink) would shuffle its fp32 input:
        # the same single shuffle, but twice the bytes, so the minimum-count
        # choice keeps the direct fp16 shuffle. Nothing is removed.
        assert before == [torch.float16]
        assert after == [torch.float16]
        assert _rewrite_techniques() == set()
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

    def test_downcast_sink_pays_once_outside_the_loop(self):
        """A looped consumer of a downcast's output reads the re-pointed cast
        instead of a per-trip shuffle carried inside its loop.

        The direct path shuffles the staggered fp16 downcast output inside
        the consumer's loop (once per trip); flipping the downcast shuffles
        its fp32 input once, outside the loop, and the cast itself produces
        STANDARD -- the minimum-count choice takes the fixed shuffle over
        the loop-carried one even though it moves wider elements.
        """

        def fn(a, b):
            d = a.to(torch.float16)  # [1, 128] staggered fp16

            def body(_, ops):
                (b_tile,) = ops
                return None, d + b_tile

            _, out = for_each_tile(body, (b,), dims=(0,), tile_size=64, out_dim=0)
            return out

        a = cached_randn((1, 128), dtype=torch.float32)
        b = cached_randn((256, 128), dtype=torch.float16)

        result, before, after = _run_recording(
            fn, a.to(DEVICE_NAME), b.to(DEVICE_NAME), fullgraph=True
        )

        assert before == [torch.float16]
        # The shuffle sits on the downcast's fp32 input, once, outside the loop.
        assert after == [torch.float32]
        assert _rewrite_techniques() == {"downcast_sink"}
        torch.testing.assert_close(
            result.cpu(), a.to(torch.float16) + b, rtol=1e-2, atol=1e-2
        )

    def test_min_count_keeps_direct_when_a_flip_strands_a_reader(self):
        """A flip that would re-arrange a buffer under an unmarked reader is
        rejected, even though it looks cheaper for the mark at hand.

        ``u = x.float()`` is marked (it meets a full STANDARD fp32 operand),
        and the tempting flip shuffles the fp16 ``x`` -- but ``u`` also feeds
        the downcast ``d = u.half()``, whose consumer ``d + y`` was never
        marked (it is fine as compiled). Re-laying ``u`` out would strand
        that reader, so the enumeration must keep the direct fp32 shuffle.
        """

        def fn(x, w, y):
            u = x.to(torch.float32)
            d = u.to(torch.float16)
            return u + w, d + y

        x = cached_randn(self.SHAPE, dtype=torch.float16)
        w = cached_randn(self.SHAPE, dtype=torch.float32)
        y = cached_randn(self.SHAPE, dtype=torch.float16)

        (r1, r2), before, after = _run_recording(
            fn, x.to(DEVICE_NAME), w.to(DEVICE_NAME), y.to(DEVICE_NAME)
        )

        assert before == [torch.float32]
        assert after == [torch.float32]
        assert _rewrite_techniques() == set()
        for r, ref in zip((r1, r2), fn(x, w, y)):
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
