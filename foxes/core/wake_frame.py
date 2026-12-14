from __future__ import annotations

from abc import abstractmethod
import numpy as np
from scipy.interpolate import interpn
from typing import TYPE_CHECKING, Any, cast

from foxes.utils import new_instance
from foxes.config import config
import foxes.variables as FV
import foxes.constants as FC

from .data import TData
from .model import Model

if TYPE_CHECKING:
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData


_WAKE_DISTANCE_BLOCK_SIZE = 32_768


def _wake_distances(points: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Calculate Euclidean distances without allocating the xyz differences."""
    distance = points[..., 0] - centres[..., 0]
    work = np.empty_like(distance)
    np.square(distance, out=distance)
    for axis in (1, 2):
        np.subtract(points[..., axis], centres[..., axis], out=work)
        np.square(work, out=work)
        np.add(distance, work, out=distance)
    np.sqrt(distance, out=distance)
    return distance


def _wake_target_radii(points: np.ndarray, hubs: np.ndarray) -> np.ndarray:
    """Bound each target's actual evaluation-point offsets over all states."""
    n_states, n_targets, n_tpoints, _ = points.shape
    step = max(1, _WAKE_DISTANCE_BLOCK_SIZE // max(1, n_states * n_tpoints))
    radii = np.empty(n_targets, dtype=np.result_type(points, hubs))
    for target_i in range(0, n_targets, step):
        s = slice(target_i, target_i + step)
        radii[s] = _wake_distances(points[:, s], hubs[:, s, None]).max(
            axis=(0, 2), initial=0.0
        )
    return radii


def _screen_wake_targets(
    source: np.ndarray,
    max_length: float,
    hubs: np.ndarray,
    radii: np.ndarray,
    selected: np.ndarray,
) -> np.ndarray:
    """Select guaranteed hits and return the targets that still need point checks."""
    n_states, n_targets, _ = hubs.shape
    step = max(1, _WAKE_DISTANCE_BLOCK_SIZE // n_states)
    candidates = np.empty(n_targets, dtype=bool)

    # Leave near-boundary and nonfinite distances to the exact point check.
    eps = 8 * np.finfo(radii.dtype).eps
    extent = radii + eps * radii + eps * max(1.0, max_length)
    for target_i in range(0, n_targets, step):
        s = slice(target_i, target_i + step)
        centres = hubs[:, s].astype(radii.dtype, copy=False)
        distance = _wake_distances(centres, source[:, None])
        selected[s] = np.any(distance < max_length - extent[s], axis=0)
        outside = (distance > max_length + extent[s]) & np.isfinite(distance)
        candidates[s] = ~selected[s] & ~np.all(outside, axis=0)
    return candidates


def _targets_within_wake_length(
    points: np.ndarray,
    source: np.ndarray,
    max_length: float,
    hub_bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Keep targets reached by any target point in any state of the chunk."""
    n_states, n_targets, n_tpoints, _ = points.shape
    selected = np.zeros(n_targets, dtype=bool)
    if not points.size:
        return selected

    # Do not infer hits from hub bounds where the exact norm could overflow.
    candidates = None
    if hub_bounds is not None:
        hubs, radii = hub_bounds
        if 0 <= max_length < np.sqrt(np.finfo(radii.dtype).max) / 2:
            candidates = _screen_wake_targets(source, max_length, hubs, radii, selected)
            if not candidates.any():
                return selected

    # Bound distance workspace independently of the state and target chunk sizes.
    target_step = max(1, min(n_targets, _WAKE_DISTANCE_BLOCK_SIZE // n_tpoints))
    for target_i in range(0, n_targets, target_step):
        target_slice = slice(target_i, target_i + target_step)
        selected_block = selected[target_slice]
        keep = selected_block
        check = None if candidates is None else candidates[target_slice]
        if check is not None:
            if not check.any():
                continue
            if check.all():
                check = None
            else:
                keep = keep[check]

        state_step = max(1, _WAKE_DISTANCE_BLOCK_SIZE // (keep.size * n_tpoints))
        for state_i in range(0, n_states, state_step):
            state_slice = slice(state_i, state_i + state_step)
            block = points[state_slice, target_slice]
            if check is not None:
                block = block[:, check]
            distance = _wake_distances(block, source[state_slice, None, None])

            # Once every target in this block is selected, later states cannot change it.
            keep |= np.any(distance <= max_length, axis=(0, 2))
            if keep.all():
                break

        if check is not None:
            selected_block[check] = keep

    return selected


class WakeFrame(Model):
    """
    Abstract base class for wake frames.

    Wake frames translate global coordinates into
    wake frame coordinates, which are then evaluated
    by wake models.

    They are also responsible for the calculation of
    the turbine evaluation order.
    """

    @abstractmethod
    def calc_order(self, algo: Algorithm, mdata: MData, fdata: FData) -> np.ndarray:
        """
        Calculates the order of turbine evaluation.

        This function is executed on a single chunk of data,
        all computations should be based on numpy arrays.

        Parameters
        ----------
        algo
            The calculation algorithm
        mdata
            The model data
        fdata
            The farm data

        Returns
        -------
        order
            The turbine order, shape: (n_states, n_turbines)

        """
        pass

    @abstractmethod
    def get_wake_coos(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData,
        downwind_index: int,
    ) -> np.ndarray:
        """
        Calculate wake coordinates of rotor points.

        Parameters
        ----------
        algo
            The calculation algorithm
        mdata
            The model data
        fdata
            The farm data
        tdata
            The target point data
        downwind_index
            The index of the wake causing turbine
            in the downwind order

        Returns
        -------
        wake_coos
            The wake frame coordinates of the evaluation
            points, shape: (n_states, n_targets, n_tpoints, 3)

        """
        pass

    def get_wake_modelling_data(
        self,
        algo: Algorithm,
        variable: str,
        downwind_index: int,
        fdata: FData,
        tdata: TData,
        target: str,
        states0: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Retrieve source-turbine data at the requested wake target shape.

        Parameters
        ----------
        algo
            The algorithm, required for data from previous iterations.
        variable
            The variable used as a farm-data key.
        downwind_index
            The source-turbine index in downwind order.
        fdata
            Chunk-local farm data; never mutated by this method.
        tdata
            Target data, including source-state indices for dynamic wakes.
        target
            ``FC.STATE_TURBINE``, ``FC.STATE_TARGET`` or
            ``FC.STATE_TARGET_TPOINT``.
        states0
            Explicit source-state indices in the current farm chunk. ``None``
            uses dynamic source indices from ``tdata`` when present, otherwise
            the current states.

        Returns
        -------
        data
            Source values with the full shape defined by ``target``. Repeated
            values use read-only broadcast views. Dynamic reconstruction uses
            private writable storage, without changing current or previous
            farm results. State-target requests round the target-point-weighted
            mean source index to its nearest integer before looking up values.

        Raises
        ------
        ValueError
            If the target or source-turbine metadata is invalid, source states
            are out of range, or required previous-iteration results are absent.

        """
        # Reconstruct dynamic source values before any broadcast expansion.
        if (
            states0 is None
            and target in (FC.STATE_TARGET, FC.STATE_TARGET_TPOINT)
            and FC.STATES_SEL in tdata
        ):
            if tdata[FC.STATE_SOURCE_ORDERI] != downwind_index:
                raise ValueError(
                    f"Wake frame '{self.name}': Expected downwind_index "
                    f"{tdata[FC.STATE_SOURCE_ORDERI]}, got {downwind_index}"
                )
            i0 = fdata.states_i0(counter=True)
            assert i0 is not None
            indices = tdata[FC.STATES_SEL]
            if target == FC.STATE_TARGET:
                indices = (tdata.tpoint_mean(FC.STATES_SEL) + 0.5).astype(
                    config.dtype_int
                )
            return self._get_source_states(
                algo, variable, downwind_index, fdata, indices, i0
            )

        # Expand source values to exactly the dimensions requested by the caller.
        s = np.s_[:] if states0 is None else states0

        if target == FC.STATE_TARGET_TPOINT:
            out = fdata[variable][s, downwind_index, None, None]
            out = np.broadcast_to(out, (out.shape[0], tdata.n_targets, tdata.n_tpoints))
        elif target in [FC.STATE_TURBINE, FC.STATE_TARGET]:
            out = fdata[variable][s, downwind_index, None]
            n_second = (
                fdata.n_turbines if target == FC.STATE_TURBINE else tdata.n_targets
            )
            out = np.broadcast_to(out, (out.shape[0], n_second))
        else:
            raise ValueError(
                f"Unkown target '{target}', choices are {FC.STATE_TURBINE}, {FC.STATE_TARGET}, {FC.STATE_TARGET_TPOINT}"
            )

        return out

    def _get_source_states(
        self,
        algo: Algorithm,
        variable: str,
        downwind_index: int,
        fdata: FData,
        indices: np.ndarray,
        states_i0: int,
    ) -> np.ndarray:
        """Gather historical and current source states without mutating either."""
        current = fdata[variable][:, downwind_index]
        previous = indices < states_i0
        out = np.empty(indices.shape, dtype=current.dtype)
        if np.any(previous):
            results = algo.farm_results_downwind
            if results is None:
                raise ValueError(
                    f"Wake frame '{self.name}': Missing previous iteration "
                    f"results for '{variable}'"
                )
            values = results[variable].to_numpy()
            old_indices = indices[previous]
            if np.any(old_indices < 0) or np.any(old_indices >= len(values)):
                raise ValueError(
                    f"Wake frame '{self.name}': Previous source states for "
                    f"'{variable}' are outside [0, {len(values)})"
                )
            out[previous] = values[old_indices, downwind_index]
        if np.any(~previous):
            new_indices = indices[~previous] - states_i0
            if np.any(new_indices >= len(current)):
                raise ValueError(
                    f"Wake frame '{self.name}': Current source states for "
                    f"'{variable}' are outside chunk [{states_i0}, "
                    f"{states_i0 + len(current)})"
                )
            out[~previous] = current[new_indices]
        return out

    def get_centreline_points(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        downwind_index: int,
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Gets the points along the centreline for given
        values of x.

        Parameters
        ----------
        algo
            The calculation algorithm
        mdata
            The model data
        fdata
            The farm data
        downwind_index
            The index in the downwind order
        x
            The wake frame x coordinates, shape: (n_states, n_points)

        Returns
        -------
        points
            The centreline points, shape: (n_states, n_points, 3)

        """
        raise NotImplementedError(
            f"Wake frame '{self.name}': Centreline points requested but not implemented."
        )

    def calc_centreline_integral(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        downwind_index: int,
        variables: list[str],
        x: np.ndarray,
        dx: float,
        wake_models: list[Any] | None = None,
        self_wake: bool = True,
        **ipars: Any,
    ) -> np.ndarray:
        """
        Integrates variables along the centreline.

        Parameters
        ----------
        algo
            The calculation algorithm
        mdata
            The model data
        fdata
            The farm data
        downwind_index
            The index in the downwind order
        variables
            The variables to be integrated
        x
            The wake frame x coordinates of the upper integral bounds,
            shape: (n_states, n_points)
        dx
            The step size of the integral
        wake_models
            The wake models to consider, default: from algo
        self_wake
            Flag for considering only wake from states_source_turbine
        ipars
            Additional interpolation parameters

        Returns
        -------
        results
            The integration results, shape: (n_states, n_points, n_vars)

        """
        # prepare:
        n_states, n_points = x.shape
        vrs = [FV.amb2var.get(v, v) for v in variables]
        n_vars = len(vrs)

        # calc evaluation points:
        xmin = 0.0
        max_wake_length_km = algo.max_wake_length_km
        xmax = min(np.nanmax(x), max_wake_length_km * 1e3)
        n_steps = int((xmax - xmin) / dx)
        if xmin + n_steps * dx < xmax:
            n_steps += 1
        n_ix = n_steps + 1
        xs = np.arange(xmin, xmin + n_ix * dx, dx)
        xpts = np.zeros((n_states, n_steps), dtype=config.dtype_double)
        xpts[:] = xs[None, 1:]
        pts = self.get_centreline_points(algo, mdata, fdata, downwind_index, xpts)

        # run ambient calculation:
        tdata = TData.from_points(
            pts,
            data={
                v: np.full((n_states, n_steps, 1), np.nan, dtype=config.dtype_double)
                for v in vrs
            },
            dims={v: (FC.STATE, FC.TARGET, FC.TPOINT) for v in vrs},
        )
        states = algo.states
        res = states.calculate(algo, mdata, fdata, tdata)
        tdata.update(res)
        amb2var = algo.get_model("SetAmbPointResults")()
        amb2var.initialize(algo, verbosity=0, force=True)
        res = amb2var.calculate(algo, mdata, fdata, tdata)
        tdata.update(res)
        del res, amb2var

        # find out if all vars ambient:
        ambient = True
        for v in variables:
            if v not in FV.amb2var:
                ambient = False
                break

        # calc wakes:
        if not ambient:
            wcalc = algo.get_model("PointWakesCalculation")(wake_models=wake_models)
            wcalc.initialize(algo, verbosity=0, force=True)
            wsrc = downwind_index if self_wake else None
            res = wcalc.calculate(algo, mdata, fdata, tdata, downwind_index=wsrc)
            tdata.update(res)
            del wcalc, res

        # collect integration results:
        iresults = np.zeros((n_states, n_ix, n_vars), dtype=config.dtype_double)
        for vi, v in enumerate(variables):
            for i in range(n_steps):
                iresults[:, i + 1, vi] = iresults[:, i, vi] + tdata[v][:, i, 0] * dx

        # interpolate to x of interest:
        qts = np.zeros((n_states, n_points, 2), dtype=config.dtype_double)
        qts[:, :, 0] = np.arange(n_states)[:, None]
        qts[:, :, 1] = x
        qts = qts.reshape(n_states * n_points, 2)
        results = interpn(
            (np.arange(n_states), xs),
            iresults,
            qts,
            bounds_error=False,
            fill_value=0.0,
            **ipars,
        )

        return results.reshape(n_states, n_points, n_vars)

    @classmethod
    def new(cls, wframe_type: str, *args: Any, **kwargs: Any) -> WakeFrame:
        """
        Run-time wake frame factory.

        Parameters
        ----------
        wframe_type
            The selected derived class name
        args
            Additional parameters for constructor
        kwargs
            Additional parameters for constructor

        """
        return cast(WakeFrame, new_instance(cls, wframe_type, *args, **kwargs))
