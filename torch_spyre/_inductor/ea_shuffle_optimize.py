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
"""Optimization decisions for ``insert_ea_shuffle``.

The pass inserts an ``aten::clone`` shuffle for every marked
``(source, target EA)`` pair. Before each insertion this module decides
whether the shuffle is needed at all, and in which form:

- ``noop``: the source already has the target arrangement -- skip.
- ``duplicate``: consumers in one loop nest share one fixed shuffle.
- ``min_count_assignment``: every other mark picks the cheapest receive
  path -- the direct insertion, or a flip of a cast in the source's
  producing chain (shuffle the cast's input once and let the conversion
  bracket, ``DtypeOpTable.ea_map``, land every buffer below it where its
  consumers want it). Flipping the cast that produces the marked source is
  ``cast_sinkable`` (upcast) or ``downcast_sink`` (downcast); flipping a
  cast further up the chain is ``bracket_cancel``.

Gated by ``config.optimize_shuffling`` (``TORCH_SPYRE_OPTIMIZE_SHUFFLING``),
read at call time. ``LAST_REWRITES``/``LAST_STATS`` describe the last run
for tests and benchmarks; they are not part of the compile's behavior.
"""

import torch
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    MutationLayoutSHOULDREMOVE,
    Pointwise,
)

from torch_spyre._C import (
    ElementArrangement,
    get_device_size_in_bytes,
)

from . import config
from .constants import STAGGERED_EAS
from .dtype_ops import DtypeOpTable
from .element_arrangement import (
    _committed_layout,
    _insert_shuffle_op,
    _with_ea,
)
from .errors import Unsupported
from .ir import FixedTiledLayout
from .loop_facts import enclosing_loops, is_looped
from .logging_utils import get_inductor_logger
from .pass_utils import redirect_computed_buffer_reads

logger = get_inductor_logger("ea_shuffle_optimize")

_PASS_NAME = "optimize_shuffling"

#: Rewrite names used in ``LAST_REWRITES`` entries.
TECHNIQUES = ("noop", "duplicate", "cast_sinkable", "downcast_sink", "bracket_cancel")

#: Arrangements a shuffle head may be asked to take.
_ALL_EAS = (ElementArrangement.STANDARD, *STAGGERED_EAS)

#: How far up the producing cast chain a flip may be placed.
_MAX_CHAIN_DEPTH = 8

#: Rewrites of the last ``insert_ea_shuffle`` run (tests, benchmarks).
LAST_REWRITES: list[dict] = []

#: Accounting of the last ``insert_ea_shuffle`` run (tests, benchmarks).
LAST_STATS: dict = {}


def _record(technique: str, name: str, src_name: str | None, stl) -> None:
    LAST_REWRITES.append(
        {
            "technique": technique,
            "shuffle": name,
            "source": src_name,
            "bytes": get_device_size_in_bytes(stl) if stl is not None else 0,
        }
    )


def _stl_of(graph: GraphLowering, name: str):
    """The committed device layout of ``name``, or None."""
    buf = _get_buf(graph, name)
    if buf is None:
        return None
    layout = buf.get_layout()
    if isinstance(layout, MutationLayoutSHOULDREMOVE):
        layout = layout.real_layout()
    if not isinstance(layout, FixedTiledLayout):
        return None
    return layout.device_layout


def _get_buf(graph: GraphLowering, name: str):
    """A graph buffer or input by name, or None (never raises)."""
    buf = graph.try_get_buffer(name)
    return graph.graph_inputs.get(name) if buf is None else buf


def _loop_nest(op) -> tuple:
    """Identity of the loops enclosing ``op`` (outermost first); () if none."""
    return tuple(level.group_path for level in enclosing_loops(op))


def _reader_ops(graph: GraphLowering, name: str) -> list:
    """Operations that read buffer ``name`` through a ``MemoryDep``."""
    readers = []
    for op in graph.operations:
        if op.get_name() == name:
            continue
        try:
            reads = op.get_read_writes().reads
        except Exception:
            continue
        if any(isinstance(d, MemoryDep) and d.name == name for d in reads):
            readers.append(op)
    return readers


def _device_bytes(graph: GraphLowering, name: str):
    """Device bytes of ``name``'s committed layout, or None."""
    stl = _stl_of(graph, name)
    return None if stl is None else get_device_size_in_bytes(stl)


def _single_input_cast(graph: GraphLowering, name: str):
    """The buffer producing ``name`` if it is a whole-tensor, single-input
    dtype conversion; else None."""
    buf = _get_buf(graph, name)
    if not isinstance(buf, ComputedBuffer) or not isinstance(buf.data, Pointwise):
        return None
    if getattr(buf, "ea_shuffle", False):
        return None
    rw = buf.get_read_writes()
    reads = [d for d in rw.reads if isinstance(d, MemoryDep)]
    if len(reads) != 1 or reads[0].index != next(iter(rw.writes)).index:
        return None
    head = _get_buf(graph, reads[0].name)
    if head is None or head.get_dtype() == buf.get_dtype():
        return None
    return buf


class _Flip:
    """A candidate chain flip: shuffle ``head`` once, re-point ``cast`` at
    it, and re-lay out ``buffers`` (source-first, up to the cast's output)
    to the arrangements in ``sim``."""

    def __init__(self, head, cast, buffers, head_ea, sim) -> None:
        self.head = head
        self.cast = cast
        self.buffers = buffers
        self.head_ea = head_ea
        self.sim = sim


class InsertionOptimizer:
    """Consulted by ``insert_ea_shuffle``'s loop before each insertion:
    ``resolve`` returns a buffer the consumer can read instead of a new
    shuffle, or None; ``note_inserted`` registers each inserted shuffle."""

    def __init__(self, graph: GraphLowering, marked: list) -> None:
        self.graph = graph
        self._marks: dict[str, list] = {}
        for op, targets in marked:
            for src, ea in targets.items():
                self._marks.setdefault(src, []).append((op, ea))
        self._shared: dict[tuple, list] = {}
        self._direct_shuffled: set[str] = set()
        self._enabled = config.optimize_shuffling

    def resolve(
        self, src_name: str, target_ea: ElementArrangement, consumer
    ) -> str | None:
        if not self._enabled:
            return None
        name = self._resolve_noop(src_name, target_ea)
        if name is not None:
            return name
        name = self._resolve_shared(src_name, target_ea, consumer)
        if name is not None:
            return name
        return self._resolve_min_count(src_name, target_ea)

    def note_inserted(
        self,
        src_name: str,
        target_ea: ElementArrangement,
        shuffle_name: str,
        consumer,
        fixed: bool,
    ) -> None:
        """Register an inserted shuffle for later sharing, and forbid later
        flips of its source (re-laying it out would stale the shuffle)."""
        LAST_STATS["inserted"] += 1
        self._direct_shuffled.add(src_name)
        if not fixed:
            return  # a loop-carried copy is tied to the consumer it serves
        self._shared.setdefault((src_name, target_ea), []).append(
            (shuffle_name, _loop_nest(consumer))
        )

    def _resolve_noop(self, src_name: str, target_ea: ElementArrangement) -> str | None:
        """The source already has the target arrangement."""
        stl = _stl_of(self.graph, src_name)
        if stl is not None and stl.element_arrangement == target_ea:
            _record("noop", src_name, src_name, stl)
            return src_name
        return None

    def _resolve_shared(
        self, src_name: str, target_ea: ElementArrangement, consumer
    ) -> str | None:
        """A fixed shuffle of the same (source, EA) in this loop nest."""
        nest = _loop_nest(consumer)
        for name, placed_nest in self._shared.get((src_name, target_ea), []):
            if placed_nest == nest:
                _record("duplicate", name, src_name, _stl_of(self.graph, name))
                return name
        return None

    def _direct_cost(self, src_name: str, target_ea: ElementArrangement):
        """Cost of the plain insertion: non-looped consumers share one
        shuffle, every looped consumer gets its own (loop-carried, once per
        trip), so ``(count, loop-carried, bytes)``."""
        looped = [
            op
            for op, ea in self._marks.get(src_name, [])
            if ea == target_ea and is_looped(op)
        ]
        non_looped = [
            op
            for op, ea in self._marks.get(src_name, [])
            if ea == target_ea and not is_looped(op)
        ]
        count = len(looped) + (1 if non_looped else 0)
        bytes_ = _device_bytes(self.graph, src_name)
        if bytes_ is None:
            return None
        return (count, 1 if looped else 0, bytes_)

    def _flip_candidates(self, src_name: str, target_ea: ElementArrangement):
        """Every valid chain flip that lands ``src_name`` on ``target_ea``.

        A flip is valid only when every reader of every re-laid-out buffer
        is the chain's next cast or a marked consumer whose target matches
        the simulated arrangement, and when none of those buffers is a
        graph output.
        """
        graph = self.graph
        if src_name in self._direct_shuffled:
            return []
        outputs = set(graph.get_output_names())
        candidates = []
        buffers = [src_name]
        producers = {}
        for _ in range(_MAX_CHAIN_DEPTH):
            cur = buffers[-1]
            if _stl_of(graph, cur) is None:
                break
            cast = _single_input_cast(graph, cur)
            if cast is None:
                break
            head_name = next(
                d.name
                for d in cast.get_read_writes().reads
                if isinstance(d, MemoryDep)
            )
            if any(name in outputs for name in buffers):
                break
            head_stl = _stl_of(graph, head_name)
            if head_stl is None:
                break
            head_dtype = _get_buf(graph, head_name).get_dtype()
            for e in _ALL_EAS:
                if e == head_stl.element_arrangement:
                    continue
                sim = self._simulate(buffers, head_name, head_dtype, e)
                if sim is None or sim[src_name] != target_ea:
                    continue
                if not self._readers_accept(buffers, sim, producers):
                    continue
                candidates.append(_Flip(head_name, cast, list(buffers), e, sim))
            producers[cur] = cast
            buffers.append(head_name)
        return candidates

    def _simulate(self, buffers: list, head_name: str, head_dtype, head_ea):
        """Arrangement each buffer takes when ``head_name`` is received in
        ``head_ea``, propagated down through ``ea_map``; None if unmappable."""
        sim = {}
        ea = head_ea
        in_dtype = head_dtype
        for name in reversed(buffers):
            buf = _get_buf(self.graph, name)
            try:
                ea = DtypeOpTable.ea_map(in_dtype, buf.get_dtype(), ea)
            except Unsupported:
                return None
            sim[name] = ea
            in_dtype = buf.get_dtype()
        return sim

    def _readers_accept(self, buffers: list, sim: dict, producers: dict) -> bool:
        """True if every reader of every re-laid-out buffer tolerates ``sim``."""
        for i, name in enumerate(buffers):
            chain_reader = producers.get(buffers[i - 1]) if i >= 1 else None
            for reader in _reader_ops(self.graph, name):
                if chain_reader is not None and reader is chain_reader:
                    continue
                marks = self._marks.get(name, [])
                if any(reader is op and ea == sim[name] for op, ea in marks):
                    continue
                return False
        return True

    def _flip_cost(self, flip: _Flip):
        """Cost of one flip: a single shuffle at the head, placed with the
        flipped cast."""
        bytes_ = _device_bytes(self.graph, flip.head)
        if bytes_ is None:
            return None
        return (1, 1 if is_looped(flip.cast) else 0, bytes_)

    def _technique_of(self, flip: _Flip) -> str:
        """The rewrite name for a flip, by where along the chain it lands."""
        if len(flip.buffers) > 1:
            return "bracket_cancel"
        if _get_buf(self.graph, flip.buffers[0]).get_dtype() == torch.float32:
            return "cast_sinkable"
        return "downcast_sink"

    def _resolve_min_count(
        self, src_name: str, target_ea: ElementArrangement
    ) -> str | None:
        """Pick the cheapest receive path; apply the flip if it wins.

        Costs are ``(shuffles, loop-carried shuffles, bytes)`` compared
        lexicographically; ties prefer the direct path, which rewrites
        nothing. Returns the re-laid-out source when a flip wins, None for
        the direct insertion.
        """
        direct = self._direct_cost(src_name, target_ea)
        best_flip, best_cost = None, None
        if direct is not None:
            for flip in self._flip_candidates(src_name, target_ea):
                cost = self._flip_cost(flip)
                if cost is not None and (best_cost is None or cost < best_cost):
                    best_flip, best_cost = flip, cost
        flip_wins = best_flip is not None and (direct is None or best_cost < direct)
        applied = self._apply_flip(best_flip, src_name) if flip_wins else False
        choice = self._technique_of(best_flip) if applied else "direct"
        LAST_STATS["path_choices"].append(
            {
                "source": src_name,
                "target": target_ea.name,
                "path": choice,
                "direct_cost": list(direct) if direct else None,
                "flip_cost": list(best_cost) if best_cost else None,
            }
        )
        return src_name if applied else None

    def _apply_flip(self, flip: _Flip, src_name: str) -> bool:
        """Insert the head shuffle, re-point the flipped cast at it, and
        re-lay out every buffer below it. Returns False (changing nothing)
        when the shuffle cannot be inserted."""
        graph = self.graph
        try:
            shuffle_buf = _insert_shuffle_op(graph, flip.head, flip.head_ea, flip.cast)
        except Unsupported as exc:
            logger.info(
                "cannot flip the cast chain of %s at %s: %s",
                src_name,
                flip.head,
                exc,
            )
            return False
        redirect_computed_buffer_reads(
            flip.cast,
            {flip.head: shuffle_buf.get_name()},
            graph.operations,
            pass_name=_PASS_NAME,
            reason="read the sunk EA shuffle",
        )
        for name in flip.buffers:
            layout = _committed_layout(graph, name)
            if layout is not None:
                _get_buf(graph, name).layout = _with_ea(layout, flip.sim[name])
        _record(
            self._technique_of(flip), src_name, src_name, _stl_of(graph, src_name)
        )
        return True


def begin_stats(marked: list) -> None:
    """Start the accounting for one ``insert_ea_shuffle`` run."""
    LAST_REWRITES.clear()
    LAST_STATS.clear()
    LAST_STATS["wanted_marks"] = [
        {"source": src, "target": ea.name}
        for _, targets in marked
        for src, ea in targets.items()
    ]
    LAST_STATS["wanted"] = len(LAST_STATS["wanted_marks"])
    LAST_STATS["inserted"] = 0
    LAST_STATS["rewrites_by_technique"] = {}
    LAST_STATS["path_choices"] = []


def end_stats(graph: GraphLowering) -> None:
    """Finish the accounting: count the shuffles left in the graph."""
    LAST_STATS["remaining"] = sum(
        1 for op in graph.operations if getattr(op, "ea_shuffle", False)
    )
    for rewrite in LAST_REWRITES:
        technique = rewrite["technique"]
        LAST_STATS["rewrites_by_technique"][technique] = (
            LAST_STATS["rewrites_by_technique"].get(technique, 0) + 1
        )
