from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Iterable, Iterator
import numpy as np
from scipy.interpolate import interpn
from typing import TYPE_CHECKING, Any, TypeAlias, cast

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
_WakeTargetBounds: TypeAlias = np.ndarray | Callable[[int], Iterable[slice]]
_WakeTargetHits: TypeAlias = np.ndarray | Callable[[int, slice], np.ndarray]


def _wake_target_radii(points: np.ndarray, hubs: np.ndarray) -> np.ndarray:
    """Bound each target's horizontal point offsets from the hub over all states."""
    n_states, n_targets, n_tpoints, _ = points.shape
    step = max(1, _WAKE_DISTANCE_BLOCK_SIZE // max(1, n_states * n_tpoints))
    radii = np.empty(n_targets, dtype=np.result_type(points, hubs))
    for target_i in range(0, n_targets, step):
        s = slice(target_i, target_i + step)
        radii[s] = np.hypot(
            points[:, s, :, 0] - hubs[:, s, None, 0],
            points[:, s, :, 1] - hubs[:, s, None, 1],
        ).max(axis=(0, 2), initial=0.0)
    return radii


def _targets_within_wake_length(
    points: np.ndarray,
    source: np.ndarray,
    direction: np.ndarray,
    max_length: float,
    radii: np.ndarray | None = None,
) -> np.ndarray:
    """Keep target columns with a potentially in-range axial station.

    With ``radii``, ``points`` contains one hub per target and the radius
    bounds any horizontal offset of the actual evaluation points from it.
    Otherwise, project the evaluation points directly. An unknown distance
    does not justify pruning the target.
    """
    n_states, n_targets, n_tpoints, _ = points.shape
    selected = np.zeros(n_targets, dtype=bool)
    if not points.size:
        return selected

    target_step = max(1, min(n_targets, _WAKE_DISTANCE_BLOCK_SIZE // n_tpoints))
    for target_i in range(0, n_targets, target_step):
        target_slice = slice(target_i, target_i + target_step)
        keep = selected[target_slice]
        state_step = max(1, _WAKE_DISTANCE_BLOCK_SIZE // (keep.size * n_tpoints))
        if radii is not None:
            extent = radii[target_slice][None, :, None]
            eps = 8 * np.finfo(radii.dtype).eps
            limit = max_length + extent * (1 + eps)
        for state_i in range(0, n_states, state_step):
            s = slice(state_i, state_i + state_step)
            block = points[s, target_slice]
            dx = (block[..., 0] - source[s, None, None, 0]) * direction[
                s, None, None, 0
            ]
            dy = (block[..., 1] - source[s, None, None, 1]) * direction[
                s, None, None, 1
            ]
            distance = np.abs(dx + dy)
            if radii is None:
                outside = distance > max_length
            else:
                # Cancellation in a hub projection can amplify roundoff near the edge.
                tolerance = eps * (np.abs(dx) + np.abs(dy) + max_length)
                outside = distance > limit + tolerance
            keep |= np.any(~outside | ~np.isfinite(distance), axis=(0, 2))
            if keep.all():
                break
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

    def output_farm_vars(self, algo: Algorithm) -> list[str]:
        """Declare ambient hub variables to retain during farm initialization.

        Parameters
        ----------
        algo
            The calculation algorithm.

        Returns
        -------
        variables
            Any of ``FV.AMB_HUB_WS`` and ``FV.AMB_HUB_WD`` required by the
            frame, or an empty list if no additional hub variables are needed.
        """
        return []

    def ordered_model_data_vars(self, algo: Algorithm) -> tuple[str, ...]:
        """Declare chunk model data already in the returned turbine order.

        Farm initialization, later solver passes and output calculations
        leave these fields unchanged when reindexing model data.

        Parameters
        ----------
        algo
            The calculation algorithm.

        Returns
        -------
        variables
            Keys written by ``calc_order()`` that must not be reindexed.
        """
        return ()

    def get_farm_wake_targets(
        self, algo: Algorithm, mdata: MData, fdata: FData
    ) -> dict[str, tuple[_WakeTargetBounds, _WakeTargetHits]]:
        """Provide optional target slices and wake hits for the farm sweep.

        A frame supplying slices must order every hit after its source in the
        sweep and include it within the source's slices. Its wake coordinate
        calculation must exclude misses in ``FC.FARM_WAKE_HITS``.

        Parameters
        ----------
        algo
            Calculation algorithm with the configured wake models.
        mdata
            Chunk model data after turbine ordering.
        fdata
            Farm data in turbine evaluation order. On later passes, the
            chunk may contain this order without the metadata from ``calc_order()``.

        Returns
        -------
        targets
            Wake model names mapped to pairs ``(bounds, hits)`` indexed in the
            order returned by ``calc_order()``. Unlisted wake models use the
            solver's usual target selection. ``bounds`` has shape
            ``(n_turbines, 2)`` with an inclusive start and exclusive stop per
            source, or is a callable yielding increasing, nonoverlapping
            contiguous slices for a source column. Equal bounds or an empty
            iterable indicate no targets. ``hits`` is a Boolean
            array on ``(FC.STATE, FC.TURBINE, FC.TARGET_TURBINE)``, where
            ``FC.TURBINE`` indexes sources, or a callable taking a source
            column and a contiguous target slice and returning only that
            slice's Boolean mask on ``(FC.STATE, FC.TARGET_TURBINE)``.
            A finite wake length can further trim the slice and its mask.
        """
        return {}

    @staticmethod
    def farm_wake_target_slices(
        bounds: _WakeTargetBounds, source: int
    ) -> Iterator[slice]:
        """Yield one source's contiguous target slices.

        Parameters
        ----------
        bounds
            Per-source bounds or slice function from ``get_farm_wake_targets()``.
        source
            Source turbine column in evaluation order.

        Yields
        ------
        targets
            Nonempty target column slices in evaluation order.
        """
        if callable(bounds):
            yield from bounds(source)
        else:
            start, stop = bounds[source]
            if start != stop:
                yield slice(start, stop)

    @staticmethod
    def farm_wake_target_mask(
        hits: _WakeTargetHits,
        source: int,
        targets: slice,
    ) -> np.ndarray:
        """Read a source mask for a target slice, adapting dense frame masks.

        Parameters
        ----------
        hits
            Dense hits or a mask function from ``get_farm_wake_targets()``.
        source
            Source turbine column in evaluation order.
        targets
            Contiguous target columns in evaluation order.

        Returns
        -------
        mask
            Boolean array of shape ``(n_states, slice_width)``.
        """
        return hits(source, targets) if callable(hits) else hits[:, source, targets]

    def limit_wake_slice(
        self,
        target_slice: slice,
        points: np.ndarray,
        max_length: float,
        algo: Algorithm,
        fdata: FData,
        source_index: int,
        wake_name: str,
        hub_bounds: tuple[np.ndarray, np.ndarray] | None = None,
        hits: np.ndarray | None = None,
    ) -> slice | None:
        """Conservatively bound a farm or point target slice by axial reach.

        Trim only endpoints proven unable to contribute in every state. The
        default keeps the slice because it has no bound on axial distance.
        The wake model enforces the inclusive cutoff within the returned slice.

        Parameters
        ----------
        target_slice
            Contiguous, forward slice of candidate target columns.
        points
            Evaluation coordinates on ``(FC.STATE, FC.TARGET, FC.TPOINT, FC.XYH)``.
        max_length
            Nonnegative axial wake length in metres.
        algo
            Algorithm supplying wake deflection and ground models.
        fdata
            Farm data in evaluation order, including the source geometry.
        source_index
            Column of the source turbine in ``fdata``.
        wake_name
            Wake model name identifying its ground treatment.
        hub_bounds
            Optional target hub coordinates and horizontal offset radii in
            metres for the full target array. Radii bound all states and points.
        hits
            Optional per-state hit mask for this source on
            ``(FC.STATE, FC.TARGET_TURBINE)``, aligned with either the
            candidate slice or the full target array.

        Returns
        -------
        targets
            The narrowed slice in the original target array, or ``None`` if
            no eligible target reaches the distance limit.

        Raises
        ------
        ValueError
            If the target slice does not have a step of one, or the maximum
            wake length is negative or NaN.
        """
        if target_slice.step not in (None, 1):
            raise ValueError(
                f"Wake frame '{self.name}': Expected a contiguous forward "
                f"wake target slice, got {target_slice!r}"
            )
        if not max_length >= 0:
            raise ValueError(
                f"Wake frame '{self.name}': Invalid wake length {max_length}"
            )
        start, stop, _ = target_slice.indices(points.shape[1])
        return slice(start, stop) if stop > start else None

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
            The model data. Declare any fields written in evaluation order
            through ``ordered_model_data_vars()``.
        fdata
            The farm data

        Returns
        -------
        order
            The turbine order, shape: (n_states, n_turbines)

        """
        pass

    def calc_ambient_order(
        self, algo: Algorithm, mdata: MData, fdata: FData
    ) -> np.ndarray:
        """Order turbines for a farm calculation without wakes.

        The ordinary order may enforce wake dependencies even when it is
        derived from ambient inflow. This hook lets frames skip those checks
        when the solver will not evaluate wakes. The default uses the same
        ordering as a waked calculation.

        Parameters
        ----------
        algo
            The calculation algorithm.
        mdata
            The chunk's model data.
        fdata
            The chunk's farm data.

        Returns
        -------
        order
            Original turbine indices in evaluation order on ``(state, turbine)``.
        """
        return self.calc_order(algo, mdata, fdata)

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
