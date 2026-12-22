"""Sparse farm wake graph operations shared by wake frames."""

from __future__ import annotations

from functools import partial
from heapq import heapify, heappop, heappush
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from foxes.config import config

if TYPE_CHECKING:
    from collections.abc import Iterator

    from foxes.core.wake_frame import _WakeTargetBounds, _WakeTargetHits


def _topological_order(
    hits: csr_matrix, projected: np.ndarray, rank: np.ndarray, state: Any, name: str
) -> np.ndarray:
    """Repair one state's order, favoring receivers of recently placed sources."""
    incoming = np.bincount(hits.indices, minlength=len(rank))
    ready = list(np.flatnonzero(incoming[projected] == 0))
    heapify(ready)
    order = np.empty_like(projected)
    for i in range(len(rank)):
        if not ready:
            _, component = connected_components(
                hits, directed=True, connection="strong"
            )
            cyclic = np.flatnonzero(np.bincount(component)[component] > 1)
            raise ValueError(
                f"{name}: Cyclic wake dependencies in state {state!r}; "
                f"turbine indices in cycles: {cyclic.tolist()}"
            )

        source = projected[heappop(ready) % len(rank)]
        order[i] = source
        targets = hits.indices[hits.indptr[source] : hits.indptr[source + 1]]
        incoming[targets] -= 1
        for target in targets[incoming[targets] == 0]:
            heappush(ready, int(rank[target]) - (i + 1) * len(rank))
    return order


def repair_order(
    hits: dict[str, csr_matrix], order: np.ndarray, states: np.ndarray, name: str
) -> np.ndarray:
    """Repair only states with backward hits; update order and return its inverse."""
    n_turbines = order.shape[1]
    rank = np.argsort(order, axis=1)
    if not order.size or not hits:
        return rank

    # Find the states whose candidate order violates at least one wake edge.
    needs_repair = np.zeros(len(order), dtype=bool)
    for hit in hits.values():
        edges = hit.tocoo(copy=False)
        state, source = np.divmod(edges.row, n_turbines)
        backward = rank[state, source] > rank[state, edges.col]
        needs_repair[state[backward]] = True

    # Union only the graphs of states that actually need a topological sort.
    for si in np.flatnonzero(needs_repair):
        rows = slice(si * n_turbines, (si + 1) * n_turbines)
        per_wake = iter(hits.values())
        union = next(per_wake)[rows]
        for hit in per_wake:
            union = union.maximum(hit[rows])
        order[si] = _topological_order(union, order[si], rank[si], states[si], name)
        rank[si, order[si]] = np.arange(n_turbines)
    return rank


def in_sweep_order(hits: csr_matrix, rank: np.ndarray) -> csr_matrix:
    """Index farm-order hits by ordered source, state and ordered receiver."""
    edges = hits.tocoo(copy=False)
    state, source = np.divmod(edges.row, rank.shape[1])
    rows = rank[state, source] * len(rank) + state
    return csr_matrix((edges.data, (rows, rank[state, edges.col])), shape=hits.shape)


def _wake_bounds(hits: csr_matrix, n_states: int) -> np.ndarray:
    """Find first and last targets of each source across all states."""
    n_turbines = hits.shape[1]
    starts = np.full(n_turbines, n_turbines, dtype=config.dtype_int)
    stops = np.zeros(n_turbines, dtype=config.dtype_int)
    row_start, row_stop = hits.indptr[:-1], hits.indptr[1:]
    rows = np.flatnonzero(row_start != row_stop)
    sources = rows // n_states
    np.minimum.at(starts, sources, hits.indices[row_start[rows]])
    np.maximum.at(stops, sources, hits.indices[row_stop[rows] - 1] + 1)
    starts[stops == 0] = 0
    return np.column_stack((starts, stops))


def _source_mask(
    hits: csr_matrix, n_states: int, source: int, targets: slice
) -> np.ndarray:
    """Expand only one source's requested state-by-target mask."""
    start, stop, _ = targets.indices(hits.shape[1])
    row = source * n_states
    pointers = hits.indptr[row : row + n_states + 1]
    receivers = hits.indices[pointers[0] : pointers[-1]]
    keep = (receivers >= start) & (receivers < stop)
    states = np.repeat(np.arange(n_states), np.diff(pointers))
    mask = np.zeros((n_states, stop - start), dtype=bool)
    mask[states[keep], receivers[keep] - start] = True
    return mask


def _source_runs(
    receivers: np.ndarray, pointers: np.ndarray, source: int
) -> Iterator[slice]:
    """Yield the contiguous runs in a source's sorted union of receivers."""
    targets = receivers[pointers[source] : pointers[source + 1]]
    if targets.size:
        start = targets[0]
        for gap in np.flatnonzero(np.diff(targets) > 1):
            yield slice(start, targets[gap] + 1)
            start = targets[gap + 1]
        yield slice(start, targets[-1] + 1)


def _run_mask(
    receivers: np.ndarray,
    states: np.ndarray,
    pointers: np.ndarray,
    n_states: int,
    source: int,
    targets: slice,
) -> np.ndarray:
    """Materialize only the sparse edges in a requested receiver run."""
    start, stop = targets.start, targets.stop
    assert start is not None and stop is not None
    row_start, row_stop = pointers[source : source + 2]
    left, right = receivers[row_start:row_stop].searchsorted([start, stop])
    edges = slice(row_start + left, row_start + right)
    mask = np.zeros((n_states, stop - start), dtype=bool)
    mask[states[edges], receivers[edges] - start] = True
    return mask


def sweep_targets(
    hits: dict[str, csr_matrix], n_states: int, *, disjoint: bool = False
) -> dict[str, tuple[_WakeTargetBounds, _WakeTargetHits]]:
    """Provide chunk-local slice bounds and mask functions for ordered hits."""
    if not disjoint or n_states == 0:
        return {
            name: (
                _wake_bounds(graph, n_states),
                partial(_source_mask, graph, n_states),
            )
            for name, graph in hits.items()
        }

    # Sort each source's edges by receiver so separated runs need no dense mask.
    result: dict[str, tuple[_WakeTargetBounds, _WakeTargetHits]] = {}
    for name, graph in hits.items():
        edges = graph.tocoo(copy=False)
        sources, states = np.divmod(edges.row, n_states)
        order = np.lexsort((edges.col, sources))
        receivers, states = edges.col[order], states[order]
        pointers = graph.indptr[::n_states]
        result[name] = (
            partial(_source_runs, receivers, pointers),
            partial(_run_mask, receivers, states, pointers, n_states),
        )
    return result
