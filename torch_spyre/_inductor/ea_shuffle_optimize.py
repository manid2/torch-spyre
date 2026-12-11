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
"""Minimize the element-arrangement shuffles ``insert_ea_shuffle`` inserted.

A shuffle is a full read-and-write copy of a tensor through the device, so it
is among the most expensive things the pre-scheduling passes can add, and
``insert_ea_shuffle`` inserts one greedily for every mixed
STANDARD/staggered operand pair. This pass looks at all of them together
(``insert_ea_shuffle`` tags each with ``ea_shuffle``) and removes or cheapens
what it can. It runs right after ``insert_ea_shuffle``, on committed layouts
(``buf.get_layout()``; the candidate-list era ``layouts``/``restick_cost_fn``
attributes are gone by then, cleaned up by ``insert_restickify``).

Ported from the ``mk/ea-shuffle-optimize`` branch (commit 129706d2), where the
insertion lived in ``validate_ops`` and layouts were still candidates; here
every layout read goes through the committed-layout helpers of
``element_arrangement`` and reader redirects rely on
``redirect_computed_buffer_reads`` alone. Gated by
``config.optimize_shuffling`` (``TORCH_SPYRE_OPTIMIZE_SHUFFLING``) while its
benefit is being measured (``tools/frontend_timing/bench_ea_shuffle.py
--optimize-shuffling``). ``config.optimize_shuffling_techniques``
(``TORCH_SPYRE_OPTIMIZE_SHUFFLING_TECHNIQUES``) restricts the run to a subset
of the techniques -- read at call time so a benchmark can measure them one at
a time (``tools/bench_hfadapters_conversion_ab.py --arm optimized
--techniques dead``).

Implemented techniques, in the order they are tried:

1. **Dead shuffle.** A shuffle nobody reads and that is not a graph output
   is deleted. Earlier rewrites below can orphan shuffles.
2. **No-op shuffle.** If the source already has the target arrangement and
   the same device geometry, the copy moves nothing; its readers read the
   source directly.
3. **Shuffle chains.** ``A -> B -> C`` through two shuffles collapses to one
   shuffle ``A -> C``; if ``A`` already has ``C``'s layout the pair cancels
   and ``C``'s readers read ``A``. This is how a shuffle in front of and
   behind the same value (``STANDARD -> staggered -> STANDARD``) disappears.
4. **Duplicate shuffles.** Several ops that need the same value in the same
   arrangement (e.g. one shuffle per looped consumer) share one shuffle.
5. **Cast sinking (the "bracket" conversion).** Spyre converts between fp16
   and fp32 by staggering the elements, and the conversion map
   (``DtypeOpTable.ea_map``) is a bracket: an fp16 value stored with
   ``FP32_TO_DL16`` up-casts to a STANDARD fp32 value, and a staggered fp32
   down-casts to STANDARD fp16. A cast therefore already undoes a stagger for
   free. ``upcast`` followed by a shuffle back to STANDARD is rewritten as
   "shuffle the fp16 input, then up-cast", which moves half the bytes and
   removes the shuffle from the wide (fp32) tensor. This is the case where a
   shuffle is not needed at all if the surrounding conversions are chosen
   as a bracket.

A shuffle is only rewritten when all of its readers are plain
``ComputedBuffer`` ops that ``redirect_computed_buffer_reads`` can rebuild
(see ``_can_redirect_readers``) and when the value is not a graph output.
Anything else is left exactly as ``insert_ea_shuffle`` produced it.

Not implemented yet (the rewrites need layout re-propagation or codegen
support that this pass cannot provide on its own):

* **Operand flipping for a bracket.** In ``(a_staggered, b_STANDARD) -> op ->
  downcast`` the shuffle can be placed on ``b`` (to the staggered EA) instead
  of ``a`` (to STANDARD). The op's output then stays staggered and the
  closing conversion restores STANDARD, so the bracket is kept and only one
  narrow operand is shuffled. It also changes the EA of every value up to the
  closing cast, whose layouts would have to be recomputed.
* **Restickify instead of cast plus shuffle.** When an edge needs both a
  stick change and an EA change, a single ``ReStickifyOpHBM`` that also
  writes the target arrangement replaces a restickify followed by a shuffle,
  saving a full pass over the tensor. It needs the restickify codegen to
  encode the EA on its output tensor.
"""

from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    MutationLayoutSHOULDREMOVE,
    Pointwise,
    Scatter,
)

from torch_spyre._C import (
    ElementArrangement,
    SpyreTensorLayout,
    get_device_size_in_bytes,
)

from . import config
from .constants import STAGGERED_EAS
from .dtype_ops import DtypeOpTable
from .element_arrangement import _insert_shuffle_op, _memory_reads
from .errors import Unsupported
from .ir import FixedTiledLayout
from .loop_node import all_ops, remove_op
from .logging_utils import get_inductor_logger
from .pass_utils import redirect_computed_buffer_reads

logger = get_inductor_logger("ea_shuffle_optimize")

_PASS_NAME = "optimize_shuffling"

#: Every technique the pass implements, by the name used in
#: ``config.optimize_shuffling_techniques`` and in ``LAST_REWRITES`` entries.
TECHNIQUES = ("dead", "noop", "chain", "duplicate", "cast_sinkable")


def _enabled_techniques() -> set[str]:
    """Techniques this compile may use (read at call time; see config).

    ``config.optimize_shuffling_techniques`` restricts the pass to a subset --
    used to attribute its benefit to one technique at a time. Unknown names are
    ignored, and an empty selection disables every rewrite (the pass then only
    counts the shuffles it leaves in place).
    """
    names = config.optimize_shuffling_techniques
    if not names:
        return set(TECHNIQUES)
    return set(names) & set(TECHNIQUES)


#: Rewrites of the last ``optimize_shuffling`` run, one dict per rewrite:
#: ``technique`` (dead/noop/chain/duplicate/cast_sinkable), ``shuffle`` and
#: ``source`` buffer names, and the shuffle's device ``bytes``. Read by
#: tests and by tools/frontend_timing/bench_ea_shuffle.py; not part of the
#: compile's behavior.
LAST_REWRITES: list[dict] = []

#: Shuffles still tagged ``ea_shuffle`` when the last run finished.
LAST_REMAINING: int = 0


def _stl_of(graph: GraphLowering, name: str) -> SpyreTensorLayout | None:
    """The committed device layout of ``name``, or None if it has none."""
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


def _record(technique: str, name: str, src_name: str | None, out_stl) -> None:
    """Note one rewrite for LAST_REWRITES readers (tests, bench script)."""
    LAST_REWRITES.append(
        {
            "technique": technique,
            "shuffle": name,
            "source": src_name,
            "bytes": get_device_size_in_bytes(out_stl) if out_stl is not None else 0,
        }
    )


def _stl_key(stl: SpyreTensorLayout) -> tuple:
    """Identity of a device layout as a comparable tuple."""
    return (
        stl.element_arrangement,
        tuple(stl.device_size),
        tuple(stl.stride_map),
        stl.device_dtype,
    )


def _shuffle_source(op) -> str | None:
    """Name of the buffer a shuffle copy reads, or None if it is not a plain copy."""
    reads = _memory_reads(op)
    return reads[0].name if len(reads) == 1 else None


def _reader_ops(graph: GraphLowering, name: str) -> list:
    """Operations that read buffer ``name`` through a ``MemoryDep``."""
    readers = []
    for op in graph.operations:
        if op.get_name() == name:
            continue
        try:
            reads = op.get_read_writes().reads
        except Exception:  # ops without read/write metadata cannot read ``name``
            continue
        if any(isinstance(d, MemoryDep) and d.name == name for d in reads):
            readers.append(op)
    return readers


def _can_redirect_readers(readers: list) -> bool:
    """True if every reader can be re-pointed to another buffer in place.

    A reader is redirectable when it is a plain ``ComputedBuffer`` that
    ``redirect_computed_buffer_reads`` can rebuild: no mutation layout (its
    target is tied to the exact producer) and no scatter (its reads are
    indexed). The layout cost functions the original pass rebuilt are gone by
    this point in the pipeline (``insert_restickify`` cleans them up), so
    there is nothing else to qualify.
    """
    for op in readers:
        if not isinstance(op, ComputedBuffer):
            return False
        if isinstance(op.get_layout(), MutationLayoutSHOULDREMOVE):
            return False
        if isinstance(op.data, Scatter):
            return False
    return True


def _redirect_readers(graph: GraphLowering, readers: list, old: str, new: str) -> None:
    """Make every op in ``readers`` read ``new`` instead of ``old``.

    ``new`` must hold the same value as ``old`` (callers check), so the
    readers' own committed layouts are unchanged. The input is rewired by
    wrapping ``inner_fn`` (never by rebuilding indices), and
    ``redirect_computed_buffer_reads`` also repoints mutation targets and
    loop inputs elsewhere in the graph that referenced the old object.
    """
    for op in readers:
        redirect_computed_buffer_reads(
            op,
            {old: new},
            graph.operations,
            pass_name=_PASS_NAME,
            reason="redirect reads past a removed EA shuffle",
        )


def _remove_shuffle(graph: GraphLowering, op) -> None:
    """Drop ``op`` from the graph the way ``deadcode_elimination`` does."""
    for leaf in all_ops([op]):
        for dep in leaf.get_read_writes().writes:
            graph.removed_buffers.add(dep.name)
    remove_op(graph.operations, op)


def _try_drop_shuffle(
    graph: GraphLowering, op, outputs: set[str], enabled: set[str]
) -> str | None:
    """Techniques 1-3: remove a dead, no-op or collapsible shuffle.

    Each technique is tried only when its name is in ``enabled`` (see
    ``_enabled_techniques``), so a restricted run can measure them one at a
    time. They share the shuffle's source/layout lookups.
    """
    name = op.get_name()
    src_name = _shuffle_source(op)
    out_stl = _stl_of(graph, name)
    if src_name is None or out_stl is None:
        return None
    src = _get_buf(graph, src_name)
    src_stl = _stl_of(graph, src_name)
    readers = _reader_ops(graph, name)

    # 1. Dead shuffle: nothing reads it and it is not a graph output.
    if "dead" in enabled and not readers and name not in outputs:
        _remove_shuffle(graph, op)
        _record("dead", name, src_name, out_stl)
        return "dead"

    # 2. No-op shuffle: the source already has the target arrangement and the
    #    same device geometry, so the copy moves nothing.
    if (
        "noop" in enabled
        and name not in outputs
        and src_stl is not None
        and _stl_key(src_stl) == _stl_key(out_stl)
        and _can_redirect_readers(readers)
    ):
        _redirect_readers(graph, readers, name, src_name)
        _remove_shuffle(graph, op)
        _record("noop", name, src_name, out_stl)
        return "noop"

    # 3. Shuffle of a shuffle: ``A -S1-> B -S2-> C`` becomes ``A -S2-> C``. If
    #    A already has C's arrangement the pair cancels and C's readers read A.
    if (
        "chain" in enabled
        and src is not None
        and getattr(src, "ea_shuffle", False)
        and src_name not in outputs
        and _can_redirect_readers([op])
    ):
        a_name = _shuffle_source(src)
        a_stl = _stl_of(graph, a_name) if a_name else None
        if a_name is not None and a_stl is not None:
            if _stl_key(a_stl) == _stl_key(out_stl) and name not in outputs:
                if _can_redirect_readers(readers):
                    _redirect_readers(graph, readers, name, a_name)
                    _remove_shuffle(graph, op)
                    _record("chain", name, src_name, out_stl)
                    return "chain"
            elif (
                a_stl.device_size == out_stl.device_size
                and a_stl.stride_map == out_stl.stride_map
                and a_stl.device_dtype == out_stl.device_dtype
            ):
                _redirect_readers(graph, [op], src_name, a_name)
                _record("chain", name, src_name, out_stl)
                return "chain"
    return None


def _try_merge_duplicates(
    graph: GraphLowering, shuffles: list, outputs: set[str]
) -> str | None:
    """Technique 4: keep one shuffle per (source, target layout)."""
    seen: dict = {}
    for op in shuffles:
        src_name, out_stl = _shuffle_source(op), _stl_of(graph, op.get_name())
        if src_name is None or out_stl is None:
            continue
        key = (
            src_name,
            out_stl.element_arrangement,
            tuple(out_stl.device_size),
            tuple(out_stl.stride_map),
        )
        keep = seen.setdefault(key, op)
        if keep is op or op.get_name() in outputs:
            continue
        readers = _reader_ops(graph, op.get_name())
        if _can_redirect_readers(readers):
            _redirect_readers(graph, readers, op.get_name(), keep.get_name())
            _remove_shuffle(graph, op)
            _record("duplicate", op.get_name(), src_name, out_stl)
            return "duplicate"
    return None


def _try_sink_shuffle_through_cast(
    graph: GraphLowering, op, outputs: set[str]
) -> str | None:
    """Technique 5: shuffle the narrow side of a cast instead of the wide one.

    Rewrites ``x -upcast-> s (staggered) -shuffle-> t (STANDARD)`` into
    ``x -shuffle-> x' -upcast-> t``. The upcast reads ``x'`` in the
    arrangement for which the hardware conversion map already yields
    STANDARD (see ``DtypeOpTable.ea_map``), so the staggering is undone by
    the cast that is executed anyway. The shuffle now moves fp16
    (2 B/element) instead of fp32 (4 B/element), halving its traffic; the
    cast keeps its output value, and ``t``'s readers need no layout update.
    """
    name = op.get_name()
    s_name = _shuffle_source(op)
    t_stl = _stl_of(graph, name)
    if s_name is None or t_stl is None or name in outputs:
        return None
    if t_stl.element_arrangement != ElementArrangement.STANDARD:
        return None
    cast = _get_buf(graph, s_name)
    if (
        not isinstance(cast, ComputedBuffer)
        or not isinstance(cast.data, Pointwise)
        or s_name in outputs
    ):
        return None
    s_stl = _stl_of(graph, s_name)
    if s_stl is None or s_stl.element_arrangement not in STAGGERED_EAS:
        return None

    # ``cast`` must be a whole-tensor, single-input conversion with no other
    # user than this shuffle.
    rw = cast.get_read_writes()
    reads = [d for d in rw.reads if isinstance(d, MemoryDep)]
    if len(reads) != 1 or reads[0].index != next(iter(rw.writes)).index:
        return None
    if [r.get_name() for r in _reader_ops(graph, s_name)] != [name]:
        return None
    x_name = reads[0].name
    x = _get_buf(graph, x_name)
    if x is None:
        return None
    x_stl = _stl_of(graph, x_name)
    if x_stl is None or x_stl.element_arrangement != ElementArrangement.STANDARD:
        return None
    if x.get_dtype() == cast.get_dtype():
        return None

    # Only the fp16 -> fp32 direction narrows the shuffled data.
    if get_device_size_in_bytes(x_stl) >= get_device_size_in_bytes(s_stl):
        return None

    # Find the input arrangement for which the cast itself produces STANDARD.
    e_in = None
    for candidate in STAGGERED_EAS:
        try:
            produced = DtypeOpTable.ea_map(x.get_dtype(), cast.get_dtype(), candidate)
        except Unsupported:
            continue
        if produced == ElementArrangement.STANDARD:
            e_in = candidate
            break
    if e_in is None:
        return None

    readers = _reader_ops(graph, name)
    if not _can_redirect_readers(readers):
        return None

    # Insert ``x' = shuffle(x, e_in)`` in front of the cast and re-point the
    # cast at it. element_arrangement's inserter tags, pads and places it.
    try:
        shuffle_buf = _insert_shuffle_op(graph, x_name, e_in, cast)
    except Unsupported as exc:
        logger.info("cannot sink shuffle %s through its cast: %s", name, exc)
        return None

    new_cast = redirect_computed_buffer_reads(
        cast,
        {x_name: shuffle_buf.get_name()},
        graph.operations,
        pass_name=_PASS_NAME,
        reason="read the sunk EA shuffle",
    )
    # The cast now yields STANDARD, which is exactly what ``op`` used to
    # hold: give it the removed shuffle's committed layout.
    new_cast.layout = op.layout
    _redirect_readers(graph, readers, name, new_cast.get_name())
    _remove_shuffle(graph, op)
    _record("cast_sinkable", name, s_name, t_stl)
    return "cast_sinkable"


def optimize_shuffling(graph: GraphLowering) -> None:
    """Minimize the shuffles ``insert_ea_shuffle`` inserted.

    See the module docstring for the techniques. Each rewrite appends to
    ``LAST_REWRITES``; ``LAST_REMAINING`` counts the shuffles left when the
    pass finishes.
    """
    global LAST_REMAINING
    LAST_REWRITES.clear()
    try:
        _optimize_shuffling(graph)
    finally:
        LAST_REMAINING = sum(
            1 for op in graph.operations if getattr(op, "ea_shuffle", False)
        )


def _optimize_shuffling(graph: GraphLowering) -> None:
    outputs = set(graph.get_output_names())
    enabled = _enabled_techniques()
    # Every successful rewrite removes at least one operation or one shuffle
    # candidate, so this loop is bounded.
    for _ in range(len(graph.operations) + 1):
        shuffles = [op for op in graph.operations if getattr(op, "ea_shuffle", False)]
        if not shuffles:
            return
        changed = False
        for op in shuffles:
            if _try_drop_shuffle(graph, op, outputs, enabled) is not None or (
                "cast_sinkable" in enabled
                and _try_sink_shuffle_through_cast(graph, op, outputs) is not None
            ):
                changed = True
                break
        if not changed and "duplicate" in enabled:
            changed = _try_merge_duplicates(graph, shuffles, outputs) is not None
        if not changed:
            return
