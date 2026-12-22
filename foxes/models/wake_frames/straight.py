"""Straight wakes ordered by rotor-to-rotor envelope intersections."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

import foxes.constants as FC
import foxes.variables as FV
from foxes.config import config
from foxes.utils import wd2uv

from ._dependency_graph import in_sweep_order, repair_order, sweep_targets
from .straight_mean_wd import StraightMeanWD

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from numpy.typing import ArrayLike

    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData, TData
    from foxes.core.wake_frame import _WakeTargetBounds, _WakeTargetHits


_TARGET_BLOCK_SIZE = 32
_MAX_SPATIAL_CANDIDATES = 2_000_000  # About 16 MB of intp indices on 64-bit systems.
_QUERY_BATCH_CANDIDATES = 16_384


def _spatial_targets(
    tree: cKDTree, centres: np.ndarray, reach: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return one state's candidate row offsets and flat receiver indices.

    Return ``None`` before materializing candidate lists if this state exceeds
    the numerical storage budget. Bound SciPy's temporary Python lists by
    batching queries by their total candidate count, except for a single
    large row that must be queried on its own.
    """
    counts = tree.query_ball_point(centres, reach, return_length=True)
    offsets = np.empty(len(counts) + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    if offsets[-1] > _MAX_SPATIAL_CANDIDATES:
        return None

    receivers = np.empty(offsets[-1], dtype=np.min_scalar_type(len(counts) - 1))
    start = 0
    while offsets[start] < offsets[-1]:
        stop = np.searchsorted(
            offsets, offsets[start] + _QUERY_BATCH_CANDIDATES, side="right"
        )
        stop = max(start + 1, int(stop) - 1)
        candidates = tree.query_ball_point(
            centres[start:stop], reach[start:stop], return_sorted=False
        )
        receivers[offsets[start] : offsets[stop]] = np.concatenate(candidates)
        start = stop
    return offsets, receivers


def _candidate_blocks(
    offsets: np.ndarray, receivers: np.ndarray
) -> Iterator[np.ndarray]:
    """Yield receiver tiles with a state axis, padding only the current tile.

    Missing slots use the source's own index, which the exact hit check
    excludes. No candidate array is stored at the maximum row width.
    """
    width = int(np.diff(offsets).max(initial=0))
    sources = np.arange(len(offsets) - 1)[:, None]
    for start in range(0, width, _TARGET_BLOCK_SIZE):
        slots = offsets[:-1, None] + np.arange(
            start, min(start + _TARGET_BLOCK_SIZE, width)
        )
        valid = slots < offsets[1:, None]
        targets = np.broadcast_to(sources, slots.shape).copy()
        targets[valid] = receivers[slots[valid]]
        del slots, valid
        yield targets[None]


def _target_blocks(
    hubs: np.ndarray,
    direction: np.ndarray,
    axial_extent: np.ndarray,
    radial_bound: np.ndarray | None,
    length: float | None,
) -> Iterator[tuple[slice, Iterator[np.ndarray]]]:
    """Yield state selections and bounded batches of candidate receiver indices.

    Each finite spatial query encloses the full eligible axial interval and
    widest radial section. If a state is not bounded or exceeds the candidate
    budget, only that state gets the unscreened target blocks.
    """
    receivers = np.arange(hubs.shape[1])[None, None, :]
    starts = range(0, hubs.shape[1], _TARGET_BLOCK_SIZE)
    if (
        length is None
        or radial_bound is None
        or not np.isfinite(radial_bound).all(axis=1).any()
    ):
        yield (
            slice(None),
            (receivers[..., start : start + _TARGET_BLOCK_SIZE] for start in starts),
        )
        return

    half_length = 0.5 * length
    centres = hubs.copy()
    centres[..., :2] += half_length * direction
    reach = np.hypot(
        half_length + axial_extent.max(axis=1, keepdims=True), radial_bound
    )
    fixed_tree = cKDTree(hubs[0]) if np.all(hubs == hubs[:1]) else None
    for si, (state_hubs, centre, radius) in enumerate(zip(hubs, centres, reach)):
        candidates = None
        if np.all(np.isfinite(centre)) and np.all(np.isfinite(radius)):
            tolerance = (
                16
                * np.finfo(hubs.dtype).eps
                * max(1.0, np.abs(state_hubs).max(), np.abs(centre).max(), radius.max())
            )
            tree = fixed_tree if fixed_tree is not None else cKDTree(state_hubs)
            candidates = _spatial_targets(tree, centre, radius + tolerance)
        blocks = (
            (receivers[..., start : start + _TARGET_BLOCK_SIZE] for start in starts)
            if candidates is None
            else _candidate_blocks(*candidates)
        )
        yield slice(si, si + 1), blocks


def _hit_block(
    hubs: np.ndarray,
    direction: np.ndarray,
    targets: np.ndarray,
    axial_extent: np.ndarray,
    radial_extent: np.ndarray,
    planar: bool,
    envelope: Callable[[ArrayLike], np.ndarray],
    xmin: float,
    length: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return state, source and receiver indices with potential wake effects.

    The last axis of ``targets`` is a receiver block; its leading axes
    broadcast over the states and sources. Distances and extents are in
    metres. For a finite limit, test overlap of the possible axial stations
    and evaluate the envelope at the farthest station still inside the limit.
    """
    states = np.arange(len(hubs))[:, None, None]
    points = hubs[states, targets]
    dx = points[..., 0] - hubs[..., 0, None]
    dy = points[..., 1] - hubs[..., 1, None]
    nx, ny = direction[..., 0, None], direction[..., 1, None]
    x = dx * nx + dy * ny
    radial = np.hypot(dy * nx - dx * ny, points[..., 2] - hubs[..., 2, None])
    axial = axial_extent[states, targets]
    if planar:
        target_wind = direction[states, targets]
        axial = axial * abs(nx * target_wind[..., 1] - ny * target_wind[..., 0])
    far = x + axial
    eligible = (far > xmin) & (targets != np.arange(hubs.shape[1])[None, :, None])
    if length is not None:
        eligible &= x - axial <= length
        far = np.minimum(far, length)
    if not eligible.any():
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, empty

    edge = envelope(np.where(eligible, far, -1.0)) + radial_extent[states, targets]
    state, source, slot = np.nonzero(eligible & (radial <= np.nextafter(edge, np.inf)))
    return state, source, np.broadcast_to(targets, far.shape)[state, source, slot]


class Straight(StraightMeanWD):
    """Follow straight wakes aligned with the wind measured at each hub.

    Farm wake calculations use conservative envelope hits. A state whose
    hits form a cycle cannot be evaluated in a single sweep. Gaussian wake
    contributions are omitted for turbine pairs outside the envelope. A
    finite wake length limits the axial interval for potential dependencies.
    Hits are kept in sparse, chunk-local storage; farm sweeps materialize
    only the mask of the current source's contiguous target slice.
    """

    def __init__(self) -> None:
        """Use the hub wind direction even after the farm rotor is evaluated."""
        super().__init__(var_wd=FV.AMB_HUB_WD)

    def output_farm_vars(self, algo: Algorithm) -> list[str]:
        """Retain the hub wind direction after rotor averaging.

        Parameters
        ----------
        algo
            The calculation algorithm.

        Returns
        -------
        variables
            The list containing ``FV.AMB_HUB_WD``.
        """
        return [FV.AMB_HUB_WD]

    def _check_farm(self, algo: Algorithm) -> None:
        """Reject configurations that can invalidate the straight hit graph."""
        if (
            algo.wake_deflection is None
            or not algo.wake_deflection.preserves_wake_support
        ):
            raise ValueError("Straight wake frame requires no wake deflection")
        outputs = algo.farm_controller.output_farm_vars(algo)
        if {FV.X, FV.Y, FV.H, FV.TXYH, FV.D}.intersection(outputs):
            raise ValueError(
                "Straight wake frame requires fixed hub positions and diameters within a state"
            )
        for name, model in algo.wake_models.items():
            if not model.affects_downwind or set(model.waked_variables()) != {FV.WS}:
                raise ValueError(
                    f"Straight wake frame requires downwind wind-deficit models, got '{name}'"
                )
            if not algo.ground_models[name].preserves_wake_support:
                raise ValueError(
                    f"Straight wake frame requires no ground images for '{name}'"
                )
            if model.envelope_requires_zero_yawm and (
                FV.YAWM in outputs or getattr(model, FV.YAWM, None) != 0
            ):
                raise ValueError(
                    f"Straight wake frame requires zero yaw misalignment for '{name}'"
                )

    def _hits(
        self, algo: Algorithm, mdata: MData, fdata: FData
    ) -> dict[str, csr_matrix]:
        """Store farm-order hits with a sparse source row per state and turbine."""
        hubs = fdata[FV.TXYH]
        radii = fdata[FV.D] / 2
        direction = wd2uv(fdata[self.var_wd], axis=-1).astype(
            config.dtype_double, copy=False
        )
        if not np.all(np.isfinite(hubs)) or not np.all(np.isfinite(direction)):
            raise ValueError(
                "Straight wake frame requires finite hub coordinates and wind directions"
            )

        fixed_yaw = FV.YAW not in (
            algo.farm_controller.output_farm_vars(algo)
            + algo.rotor_model.output_farm_vars(algo)
        )
        n_states, n_turbines = radii.shape
        length = algo.max_wake_length_km * 1e3 if algo.has_max_wake_length else None
        if length is not None:
            if np.isposinf(length):
                length = None
            elif not np.isfinite(length) or length < 0:
                raise ValueError(
                    "Straight wake frame requires a nonnegative wake length"
                )
        hits = {}
        for name, model in algo.wake_models.items():
            partial_wake = algo.partial_wakes[name]
            hub_extent = partial_wake.hub_wake_extent(algo, fdata)
            geometry = (
                (0.0, True)
                if hub_extent is not None
                else partial_wake.wake_point_extent(algo)
            )
            if geometry is None:
                raise ValueError(
                    f"Straight wake frame cannot bound the sampling extent for '{name}'"
                )
            scale, planar = geometry
            if not np.isfinite(scale) or scale < 0:
                raise ValueError(
                    f"Straight wake frame requires a finite nonnegative sampling extent for '{name}'"
                )
            growing = (
                model.envelope_is_nondecreasing or model.has_linear_support_envelope
            )
            if scale > 0 and not growing:
                raise ValueError(
                    f"Straight wake frame needs a known nondecreasing envelope "
                    f"for non-centre quadrature in '{name}'"
                )
            bind_envelope = partial(
                model.get_envelope, algo, ti_max=np.inf, k_max=np.inf, amb_ti_min=0.0
            )
            envelope = bind_envelope(mdata, fdata)
            axial = scale * radii
            if hub_extent is None:
                radial = max(1.0, scale) * radii
            else:
                radial = np.broadcast_to(hub_extent, radii.shape)
                if not np.all(np.isfinite(radial) & (radial >= 0.0)):
                    raise ValueError(
                        f"Straight wake frame requires a finite nonnegative hub extent for '{name}'"
                    )
            radial_bound = (
                envelope(length) + radial.max(axis=1, keepdims=True)
                if length is not None and growing
                else None
            )
            rows, receivers = [], []
            use_planar = bool(scale and fixed_yaw and planar)
            for states, blocks in _target_blocks(
                hubs, direction, axial, radial_bound, length
            ):
                state_envelope = envelope
                if n_states > 1 and states.start is not None:
                    state_mdata = cast("MData", mdata.get_slice(FC.STATE, states))
                    state_mdata.extra_data.update(mdata.extra_data)
                    state_fdata = cast("FData", fdata.get_slice(FC.STATE, states))
                    state_fdata.extra_data.update(fdata.extra_data)
                    state_envelope = bind_envelope(state_mdata, state_fdata)
                for columns in blocks:
                    state, source, target = _hit_block(
                        hubs[states],
                        direction[states],
                        columns,
                        axial[states],
                        radial[states],
                        use_planar,
                        state_envelope,
                        model.envelope_x_min,
                        length,
                    )
                    if len(target):
                        rows.append((state + (states.start or 0)) * n_turbines + source)
                        receivers.append(target)
            shape = (n_states * n_turbines, n_turbines)
            hits[name] = (
                csr_matrix(
                    (
                        np.ones(sum(map(len, rows)), dtype=bool),
                        (np.concatenate(rows), np.concatenate(receivers)),
                    ),
                    shape=shape,
                )
                if rows
                else csr_matrix(shape, dtype=bool)
            )
        return hits

    def get_farm_wake_targets(
        self, algo: Algorithm, mdata: MData, fdata: FData
    ) -> dict[str, tuple[_WakeTargetBounds, _WakeTargetHits]]:
        """Bound each source's target slice by its first and last envelope hits.

        Parameters
        ----------
        algo
            Algorithm supplying all configured wake models.
        mdata
            Chunk model data, optionally with hits from ``calc_order()``.
        fdata
            Farm data indexed in evaluation order. Used to rebuild hits
            when a new solver pass starts without the original chunk data.

        Returns
        -------
        targets
            Per-wake inclusive starts and exclusive stops, paired with
            a function that materializes the Boolean hits for one source
            and contiguous target slice. Bounds span the hits across states.
        """
        n_states, n_turbines = fdata[FV.D].shape
        hits = mdata.extra_data.get(self.var("ordered_hits"))
        if hits is None:
            rank = np.broadcast_to(np.arange(n_turbines), (n_states, n_turbines))
            hits = {
                name: in_sweep_order(hit, rank)
                for name, hit in self._hits(algo, mdata, fdata).items()
            }
        return sweep_targets(hits, n_states)

    def calc_order(self, algo: Algorithm, mdata: MData, fdata: FData) -> np.ndarray:
        """Return original turbine indices in evaluation order for each state.

        Parameters
        ----------
        algo
            Calculation using downwind wind-deficit models.
        mdata
            Chunk model data. Sparse per-wake hits in evaluation order are
            stored as worker-local metadata, not dimensioned model variables.
        fdata
            Hub positions, diameters and hub wind directions in farm order.

        Returns
        -------
        order
            Original turbine indices on ``(FC.STATE, FC.TURBINE)``.

        Raises
        ------
        ValueError
            If the configuration, wake length or sampling extent is invalid,
            or a state has cyclic hits.
        NotImplementedError
            If a wake model does not provide an envelope.
        """
        self._check_farm(algo)
        order = super().calc_order(algo, mdata, fdata)
        if not order.size:
            return order
        hits = self._hits(algo, mdata, fdata)
        if not hits:
            return order

        states = (
            mdata[FC.STATE]
            if FC.STATE in mdata
            else (fdata.states_i0(counter=True) or 0) + np.arange(len(order))
        )
        rank = repair_order(hits, order, states, "Straight wake frame")
        mdata.extra_data[self.var("ordered_hits")] = {
            name: in_sweep_order(hit, rank) for name, hit in hits.items()
        }
        return order

    def get_wake_coos(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        downwind_index: int,
    ) -> np.ndarray:
        """Project onto the hub wind direction, excluding farm-slice misses.

        Parameters
        ----------
        algo
            Calculation algorithm.
        mdata
            Chunk model data.
        fdata
            Farm data, including the sampled hub wind direction.
        tdata
            Target points and, for farm contributions, ``FC.FARM_WAKE_HITS``.
        downwind_index
            Source turbine column in the supplied farm data.

        Returns
        -------
        wake_coos
            Axial, lateral and vertical coordinates on
            ``(FC.STATE, FC.TARGET, FC.TPOINT, FC.XYH)`` in metres.
            Farm-slice misses have negative axial coordinates.

        Raises
        ------
        ValueError
            If the measured hub direction is missing from the farm data.
        """
        if self.var_wd not in fdata:
            raise ValueError(
                f"Straight wake frame requires '{self.var_wd}' in farm results; "
                "retain the wake frame's required farm variables"
            )
        coos = super().get_wake_coos(algo, mdata, fdata, tdata, downwind_index)
        if FC.FARM_WAKE_HITS in tdata:
            np.copyto(coos[..., 0], -1, where=~tdata[FC.FARM_WAKE_HITS])
        return coos
