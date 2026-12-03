"""Bounded arbitrary-point collection and worker-side weighted means."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from xarray import Dataset

import foxes.constants as FC
import foxes.variables as FV
from foxes.utils import Dict, write_nc

from ._units import _set_units
from .point_results import PointResultsOutput

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from foxes.core import Algorithm, FData, MData, TData
    from foxes.core.model import LoadedData


class PointCalculator(PointResultsOutput):
    """Collect configured or supplied points through the ordinary output lifecycle.

    State means transport weighted sums, not full state histories. Farm runs
    evaluate configured locations in bounded point blocks without nested engines.

    Configure points, fields and optional state reduction.
    """

    def __init__(
        self,
        points: ArrayLike | None = None,
        variables: list[str] | None = None,
        states_mean: bool = False,
        weight_turbine: int = 0,
        to_file: str | None = None,
        write_pars: dict[str, Any] | None = None,
        result_name: str | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        points
            Coordinate configuration in metres, shaped ``(n_points, 3)`` or
            ``(n_states, n_points, 3)``. ``None`` requires supplied point data.
            Supplied target data takes precedence. The configuration is stashed
            while the output runs.
        variables
            Point fields; ``None`` selects wind speed.
        states_mean
            Return normalized weighted means on ``(FC.POINT,)`` instead of
            state-resolved fields. Zero-weight samples do not propagate NaNs.
        weight_turbine
            Original farm turbine position supplying state weights for means.
        to_file
            Optional NetCDF filename, written once on the parent. Coordinates
            are included as ``x``, ``y`` and ``z`` in both files and results.
        write_pars
            Options for ``foxes.utils.write_nc``. Verbosity defaults to the
            executing algorithm's level.
        result_name
            Final result key; ``None`` uses this output's model name.
        kwargs
            Result naming, output paths and common options.
        """
        fields = [FV.WS] if variables is None else list(variables)
        super().__init__(variables=fields, aggregate_states=states_mean, **kwargs)
        self._mdata_variables = None
        self._fdata_variables = None
        self.result_name = result_name or self.name
        if not fields or any(not isinstance(v, str) or not v for v in fields):
            raise ValueError("PointCalculator: variables must contain field names")
        if isinstance(weight_turbine, bool) or not isinstance(weight_turbine, int):
            raise ValueError("PointCalculator: weight_turbine must be an integer")
        self.points = points
        self.fields = tuple(fields)
        self.states_mean = states_mean
        self.weight_turbine = weight_turbine
        self.to_file = to_file
        self.write_pars = {} if write_pars is None else dict(write_pars)

    def get_result_key(self, result_name: str) -> str:
        """Resolve a final result key for this calculator.

        Parameters
        ----------
        result_name
            Logical result name. ``"result"`` denotes the calculator dataset.

        Returns
        -------
        key
            Mapped name, or the configured dataset key or a model-specific key.
        """
        default = self.result_name if result_name == "result" else self.var(result_name)
        return self._result_name_map.get(result_name, default)

    @property
    def _results_key(self) -> str:
        """Share means only with calculators using the same farm weight source."""
        key = super()._results_key
        if self.states_mean:
            return f"{key}__farm_weight_{self.weight_turbine}"
        return key

    def initialize(
        self,
        algo: Algorithm,
        loaded_data: LoadedData | None = None,
        force: bool = False,
        verbosity: int = 0,
    ) -> LoadedData:
        """Initialize scientific point dependencies and validate the weight source.

        Parameters
        ----------
        algo
            Algorithm supplying point models and the farm turbine count.
        loaded_data
            Model data to extend without loading the configured coordinates.
        force
            Reinitialize scientific dependencies.
        verbosity
            Initialization verbosity.

        Returns
        -------
        loaded_data
            Combined loaded model data.

        Raises
        ------
        ValueError
            If the weight turbine for a state mean is outside the farm.
        """
        if (
            self.states_mean
            and not -algo.n_turbines <= self.weight_turbine < algo.n_turbines
        ):
            raise ValueError(f"{self.name}: weight_turbine outside the farm")
        if not self.initialized or force:
            self._point_models, self._point_parameters = algo._collect_point_models()
        return super().initialize(algo, loaded_data, force, verbosity)

    def get_calc_points(self, algo: Algorithm) -> np.ndarray | None:
        """Return configured locations without copying an input array.

        Parameters
        ----------
        algo
            Algorithm supplying the total state count.

        Returns
        -------
        points
            Static ``(n_points, 3)`` or state-dependent
            ``(n_states, n_points, 3)`` coordinates in metres, or ``None`` if
            this output needs supplied targets or a sibling's point source.

        Raises
        ------
        ValueError
            If the configured coordinates have an invalid shape or values.
        """
        if self.points is None:
            return None
        points = np.asarray(self.points)
        if (
            points.ndim not in (2, 3)
            or points.shape[-1] != 3
            or points.shape[-2] == 0
            or points.dtype.kind not in "biuf"
            or not np.all(np.isfinite(points))
            or points.ndim == 3
            and points.shape[0] != algo.n_states
        ):
            raise ValueError(
                f"{self.name}: Expected finite (n_points, 3) or "
                f"(n_states, n_points, 3) coordinates, got {points.shape}"
            )
        return points

    def set_running(
        self,
        algo: Algorithm,
        data_stash: dict[str, dict[str, Any]] | None,
        sel: dict[str, Any] | None = None,
        verbosity: int = 0,
    ) -> None:
        """Stash raw coordinate configuration before read-only worker execution.

        Parameters
        ----------
        algo
            Executing algorithm.
        data_stash
            Lifecycle-owned parent stash, or ``None`` to discard configuration.
        sel
            Engine state selection.
        verbosity
            Lifecycle verbosity.
        """
        super().set_running(algo, data_stash, sel, verbosity)
        if data_stash is not None:
            data_stash[self.name]["points"] = self.points
        self.points = None

    def unset_running(
        self,
        algo: Algorithm,
        data_stash: dict[str, dict[str, Any]] | None,
        sel: dict[str, Any] | None = None,
        verbosity: int = 0,
    ) -> None:
        """Restore coordinate configuration after worker execution.

        Parameters
        ----------
        algo
            Executing algorithm.
        data_stash
            Parent stash containing original constructor coordinates.
        sel
            Engine state selection.
        verbosity
            Lifecycle verbosity.
        """
        super().unset_running(algo, data_stash, sel, verbosity)
        if data_stash is not None:
            self.points = data_stash[self.name].pop("points")

    def calculate(  # type: ignore[override]
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData | None,
        model_results: Any,
        chunk_results: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Collect shared point fields with the configured turbine's state weights.

        Parameters
        ----------
        algo
            Executing algorithm.
        mdata
            Chunk metadata and any run-owned farm calculation coordinates.
        fdata
            Farm inputs and the selected turbine's state weights.
        tdata
            Supplied target data, or ``None`` to reuse or calculate configured points.
        model_results
            Scientific calculation returns; fields are read from target data.
        chunk_results
            Shared chunk-result mapping, or ``None`` to create it.

        Returns
        -------
        chunk_results
            Shared point payload extended with the requested fields. State
            statistics are only shared by calculators using the same turbine.

        Raises
        ------
        ValueError
            If a state mean has more than one target point per target.
        """
        # Explicit turbine weights belong to this calculation, not the source data.
        targets = self._get_point_data(algo, mdata, fdata, tdata)
        if self.states_mean:
            from foxes.core import TData

            if targets.n_tpoints != 1:
                raise ValueError(
                    f"{self.name}: PointCalculator requires one tpoint per target"
                )
            weights = fdata[FV.WEIGHT]
            if weights.ndim == 2:
                weights = weights[:, self.weight_turbine]
            weights = np.broadcast_to(weights, (mdata.n_states,))[:, None, None]
            targets = TData(data=dict(targets), dims=targets.dims.copy())
            targets.add(
                FV.WEIGHT,
                np.broadcast_to(weights, (mdata.n_states, targets.n_targets, 1)),
                (FC.STATE, FC.TARGET, FC.TPOINT),
            )
        return super().calculate(algo, mdata, fdata, targets, {}, chunk_results)

    def finalize_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        collected_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Format this calculator's fields without consuming shared point chunks.

        Parameters
        ----------
        algo
            Executing algorithm and default writing verbosity.
        n_chunks_states
            Total engine state chunks.
        n_chunks_targets
            Total target tiles per state chunk.
        collected_results
            Shared point chunks and this output's private formatting inputs.

        Returns
        -------
        output_results
            The selected point dataset under this calculator's final result key.
        """
        # Formatting diverges only after the inherited point collection is complete.
        data = self._create_dataset(
            collected_results[self._results_key], n_chunks_states, n_chunks_targets
        )
        result = self.process(algo, data, collected_results)
        return Dict({self.get_result_key("result"): result}, _name="output_results")

    def process(
        self, algo: Algorithm, data: Dataset, output_results: Dict[str, Any]
    ) -> Dataset:
        """Return point fields with compact coordinates and optionally write once.

        Parameters
        ----------
        algo
            Executing algorithm; no additional science is performed.
        data
            State-resolved point fields or merged weighted means.
        output_results
            Run-owned output results; unused by numerical point outputs.

        Returns
        -------
        points
            Selected fields and ``x/y/z`` coordinates, preserving point order.
            Static coordinates use independent one-dimensional arrays.
            Known scientific fields have ``units`` attributes; coordinates use
            metres, including in state-mean results and written NetCDF files.
        """
        # Both raw and reduced point datasets carry the same physical coordinates.
        points = [data[v].to_numpy() for v in (FV.X, FV.Y, FV.H)]
        dims = data[FV.X].dims
        if not self.states_mean:
            if all(
                values.strides[0] == 0
                or np.array_equal(
                    values, np.broadcast_to(values[:1], values.shape), equal_nan=True
                )
                for values in points
            ):
                points = [values[0].copy() for values in points]
                dims = (FC.POINT,)
        data = (
            data[list(self.fields)]
            .drop_vars([v for v in (FV.X, FV.Y, FV.H) if v not in self.fields])
            .assign({axis: (dims, values) for axis, values in zip("xyz", points)})
        )

        _set_units(data)
        if self.to_file is not None:
            options = {"verbosity": algo.verbosity, **self.write_pars}
            write_nc(data, self.get_fpath(self.to_file), **options)

        return data
