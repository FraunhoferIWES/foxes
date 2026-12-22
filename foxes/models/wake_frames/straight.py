"""Straight wakes ordered by rotor-to-rotor envelope intersections."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse.csgraph import connected_components

import foxes.constants as FC
import foxes.variables as FV
from foxes.config import config
from foxes.models.ground_models.no_ground import NoGround
from foxes.models.partial_wakes.centre import PartialCentre
from foxes.models.partial_wakes.rotor_points import RotorPoints
from foxes.models.partial_wakes.segregated import PartialSegregated
from foxes.models.wake_deflections.no_deflection import NoDeflection
from foxes.models.wake_models import wind
from foxes.utils import wd2uv

from .straight_mean_wd import StraightMeanWD

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData, TData


_GROWING_ENVELOPES = (
    wind.JensenWake,
    wind.JensenTurbOParkWake,
    wind.Bastankhah2014,
    wind.Bastankhah2016,
    wind.TurbOParkWake,
    wind.TurbOParkWakeIX,
)
_TARGET_BLOCK_SIZE = 32


def _topological_order(
    hits: np.ndarray, projected: np.ndarray, states: np.ndarray
) -> np.ndarray:
    """Repair projection orders, taking one topological step in every state.

    Parameters
    ----------
    hits
        Dependencies indexed by state, projected source and projected target.
    projected
        Original turbine indices in projection order for each state.
    states
        State labels used in cycle diagnostics.

    Returns
    -------
    order
        Indices into each state's projection order.
    """
    incoming = hits.sum(axis=1)
    n_states, n_turbines = incoming.shape
    state_sel = np.arange(n_states)
    rank = np.arange(n_turbines)
    priority = np.broadcast_to(rank, incoming.shape).copy()
    order = np.empty_like(projected)
    for i in range(n_turbines):
        source = np.where(incoming == 0, priority, n_turbines).argmin(axis=1)
        blocked = incoming[state_sel, source] != 0
        if blocked.any():
            si = blocked.argmax()
            _, component = connected_components(
                hits[si], directed=True, connection="strong"
            )
            cyclic = np.sort(projected[si, np.bincount(component)[component] > 1])
            raise ValueError(
                f"Straight wake frame: Cyclic wake dependencies in state {states[si]!r}; "
                f"turbine indices in cycles: {cyclic.tolist()}"
            )

        order[:, i] = source
        downstream = hits[state_sel, source]
        incoming[state_sel, source] = -1
        incoming -= downstream
        # A newer source wins over any earlier source, with projection breaking ties.
        np.copyto(priority, rank - (i + 1) * n_turbines, where=downstream)
    return order


class Straight(StraightMeanWD):
    """Follow straight wakes aligned with the wind measured at each hub.

    Farm wake calculations use conservative envelope hits. A state whose
    hits form a cycle cannot be evaluated in a single sweep. Gaussian wake
    contributions are omitted for turbine pairs outside the envelope.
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
        if not isinstance(algo.wake_deflection, NoDeflection):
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
            if not isinstance(algo.ground_models[name], NoGround):
                raise ValueError(
                    f"Straight wake frame requires no ground images for '{name}'"
                )
            if isinstance(model, wind.Bastankhah2016) and (
                FV.YAWM in outputs or getattr(model, FV.YAWM) != 0
            ):
                raise ValueError(
                    f"Straight wake frame requires zero yaw misalignment for '{name}'"
                )

    def _hits(
        self, algo: Algorithm, mdata: MData, fdata: FData
    ) -> dict[str, np.ndarray]:
        """Screen pairs in farm order, retaining potential rotor-edge hits."""
        hubs = fdata[FV.TXYH]
        radii = fdata[FV.D] / 2
        direction = wd2uv(fdata[self.var_wd], axis=-1).astype(
            config.dtype_double, copy=False
        )
        if not np.all(np.isfinite(hubs)) or not np.all(np.isfinite(direction)):
            raise ValueError(
                "Straight wake frame requires finite hub coordinates and wind directions"
            )

        envelopes = {
            name: model.get_envelope(
                algo, mdata, fdata, ti_max=np.inf, k_max=np.inf, amb_ti_min=0.0
            )
            for name, model in algo.wake_models.items()
        }
        sampled = {
            name: self._sampling_extent(algo, name, radii)
            for name, partial in algo.partial_wakes.items()
            if not isinstance(partial, PartialCentre)
        }
        fixed_yaw = FV.YAW not in (
            algo.farm_controller.output_farm_vars(algo)
            + algo.rotor_model.output_farm_vars(algo)
        )
        n_states, n_turbines = radii.shape
        hits = {
            name: np.empty((n_states, n_turbines, n_turbines), dtype=bool)
            for name in envelopes
        }

        # Keep the pairwise geometry workspace bounded by a block of targets.
        centres = hubs[:1] if np.all(hubs == hubs[:1]) else hubs
        level_hubs = np.all(centres[..., 2] == centres[:, :1, 2])
        nx, ny = direction[:, :, 0, None], direction[:, :, 1, None]
        for i in range(0, n_turbines, _TARGET_BLOCK_SIZE):
            s = slice(i, i + _TARGET_BLOCK_SIZE)
            dx = centres[:, None, s, 0] - centres[:, :, None, 0]
            dy = centres[:, None, s, 1] - centres[:, :, None, 1]
            x = dx * nx + dy * ny
            lateral = dy * nx - dx * ny
            r = (
                np.abs(lateral)
                if level_hubs
                else np.hypot(lateral, centres[:, None, s, 2] - centres[:, :, None, 2])
            )
            for name, envelope in envelopes.items():
                if name in sampled:
                    radius, planar = sampled[name]
                    extent = radius[:, None, s]
                    if fixed_yaw and planar:
                        # A disk aligned with the source wind has no axial extent.
                        swing = abs(
                            nx * direction[:, None, s, 1]
                            - ny * direction[:, None, s, 0]
                        )
                        reach = x + extent * swing
                    else:
                        reach = x + extent
                else:
                    reach, extent = x, radii[:, None, s]
                edge = np.nextafter(envelope(reach) + extent, np.inf)
                xmin = 1e-8 if type(algo.wake_models[name]) in _GROWING_ENVELOPES else 0
                hits[name][:, :, s] = (reach > xmin) & (r <= edge)

        diagonal = np.arange(n_turbines)
        for hit in hits.values():
            hit[:, diagonal, diagonal] = False
        return hits

    def _sampling_extent(
        self, algo: Algorithm, name: str, radii: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        """Bound point offsets and identify quadrature in the rotor plane."""
        if type(algo.wake_models[name]) not in _GROWING_ENVELOPES:
            raise ValueError(
                f"Straight wake frame needs a known nondecreasing envelope "
                f"for non-centre quadrature in '{name}'"
            )
        partial = algo.partial_wakes[name]
        if isinstance(partial, PartialSegregated):
            rotor = partial.rotor
        elif type(partial) is RotorPoints:
            rotor = algo.rotor_model
        else:
            raise ValueError(
                f"Straight wake frame cannot bound the sampling extent for '{name}'"
            )
        design = rotor.design_points()
        scale = np.linalg.norm(design, axis=1).max(initial=1.0)
        return scale * radii, bool(np.all(design[:, 0] == 0))

    def _farm_hits_key(self, wake_name: str) -> str:
        return self.var(f"farm_hits_{wake_name}")

    def ordered_model_data_vars(self, algo: Algorithm) -> tuple[str, ...]:
        """Declare the envelope-hit matrices with both turbine axes ordered.

        Parameters
        ----------
        algo
            The calculation algorithm.

        Returns
        -------
        variables
            The chunk model-data key for each wake model's envelope hits.
        """
        return tuple(self._farm_hits_key(name) for name in algo.wake_models)

    def get_farm_wake_targets(
        self, algo: Algorithm, mdata: MData, fdata: FData
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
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
            Boolean envelope hits on
            ``(FC.STATE, FC.TURBINE, FC.TARGET_TURBINE)``. Bounds span the
            hits across all states in the chunk.
        """
        keys = {name: self._farm_hits_key(name) for name in algo.wake_models}
        hits = (
            {name: mdata[key] for name, key in keys.items()}
            if any(key in mdata for key in keys.values())
            else self._hits(algo, mdata, fdata)
        )
        return {name: (self._wake_bounds(hit), hit) for name, hit in hits.items()}

    @staticmethod
    def _wake_bounds(hits: np.ndarray) -> np.ndarray:
        columns = hits.any(axis=0)
        bounds = np.zeros((columns.shape[0], 2), dtype=config.dtype_int)
        if columns.size:
            bounds[:, 0] = columns.argmax(axis=1)
            bounds[:, 1] = np.where(
                columns.any(axis=1),
                columns.shape[1] - columns[:, ::-1].argmax(axis=1),
                0,
            )
        return bounds

    def calc_order(self, algo: Algorithm, mdata: MData, fdata: FData) -> np.ndarray:
        """Return original turbine indices in evaluation order for each state.

        Parameters
        ----------
        algo
            Calculation using downwind wind-deficit models.
        mdata
            Chunk model data, updated with per-wake hits in evaluation order.
        fdata
            Hub positions, diameters and hub wind directions in farm order.

        Returns
        -------
        order
            Original turbine indices on ``(FC.STATE, FC.TURBINE)``.

        Raises
        ------
        ValueError
            If the configuration is unsupported or a state has cyclic hits.
        NotImplementedError
            If a wake model does not provide an envelope.
        """
        self._check_farm(algo)
        order = super().calc_order(algo, mdata, fdata)
        hits = self._hits(algo, mdata, fdata)
        if not hits or not order.size:
            return order

        # The projection order is already valid if all hits lie above the diagonal.
        state_sel = np.arange(len(order))[:, None, None]
        backward = np.tri(order.shape[1], k=-1, dtype=bool)
        needs_repair = np.zeros(len(order), dtype=bool)
        for name, hit in hits.items():
            projected = hit[state_sel, order[:, :, None], order[:, None, :]]
            hits[name] = projected
            needs_repair |= projected.any(axis=(1, 2), where=backward)

        if needs_repair.any():
            repair = np.flatnonzero(needs_repair)
            per_wake = iter(hits.values())
            union = next(per_wake)[repair]
            for hit in per_wake:
                union |= hit[repair]
            states = (
                mdata[FC.STATE][repair]
                if FC.STATE in mdata
                else (fdata.states_i0(counter=True) or 0) + repair
            )
            revised = _topological_order(union, order[repair], states)
            for hit in hits.values():
                hit[repair] = hit[
                    repair[:, None, None], revised[:, :, None], revised[:, None, :]
                ]
            order[repair] = order[repair[:, None], revised]

        for name, hit in hits.items():
            mdata.add(
                self._farm_hits_key(name),
                hit,
                (FC.STATE, FC.TURBINE, FC.TARGET_TURBINE),
            )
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
