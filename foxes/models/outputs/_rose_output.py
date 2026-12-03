"""Rose histograms with shared point evaluation and private bin accumulators."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

import foxes.constants as FC
import foxes.variables as FV
from foxes.utils import Dict

from ._aggregation import _DIRECTIONS, _angle
from ._result_data import _Results
from ._units import _normalize_farm_power, _power_unit, _set_units
from .point_results import PointResultsOutput

if TYPE_CHECKING:
    from xarray import Dataset

    from foxes.core import Algorithm, FData, MData, TData
    from foxes.core.model import LoadedData


class RoseOutput(PointResultsOutput):
    """Reduce selected farm/point samples into fixed-size bin accumulators."""

    ws_bins: Sequence[float]
    wd_sectors: int
    ws_var: str
    wd_var: str
    turbine: int
    point: int
    variable: str
    add_inf: bool
    plot_pars: dict[str, Any]

    def __init__(
        self, result_name: str | None = None, use_points: bool = False, **kwargs: Any
    ) -> None:
        """
        Parameters
        ----------
        result_name
            Final histogram result key; ``None`` uses the model name.
        use_points
            Read target fields from supplied or shared calculated points.
            Otherwise, read farm samples directly.
        kwargs
            Point-result selection and common output constructor options.
        """
        # Farm and point roses retain only binning and source configuration.
        super().__init__(**kwargs)
        self._mdata_variables = None
        self._fdata_variables = None
        self.result_name = result_name or self.name
        self.use_points = use_points

    def get_result_key(self, result_name: str) -> str:
        default = self.result_name if result_name == "result" else self.var(result_name)
        return self._result_name_map.get(result_name, default)

    def get_initial_collected_results(
        self,
        algo: Algorithm,
        model_data: Dataset | None = None,
        farm_data: Dataset | None = None,
        point_data: Dataset | None = None,
        extra_data: dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Retain this rose's plotting options in its initial results.

        Parameters
        ----------
        algo
            Calculation algorithm.
        model_data
            Initial model dataset forwarded to the base hook.
        farm_data
            Initial farm dataset forwarded to the base hook.
        point_data
            Initial target dataset forwarded to the base hook.
        extra_data
            Additional model inputs forwarded unchanged.

        Returns
        -------
        output_results
            Run-owned results borrowing the original plotting options.
        """
        results = super().get_initial_collected_results(
            algo, model_data, farm_data, point_data, extra_data
        )
        dict.update(results, {self.var("plot_pars"): self.plot_pars})
        return results

    def set_running(
        self,
        algo: Algorithm,
        data_stash: dict[str, dict[str, Any]] | None,
        sel: dict[str, Any] | None = None,
        verbosity: int = 0,
    ) -> None:
        """Stash this rose's plotting options before worker serialization.

        Parameters
        ----------
        algo
            Calculation algorithm.
        data_stash
            Lifecycle stash preserving the original options, or ``None``.
        sel
            Engine state selection.
        verbosity
            Lifecycle verbosity.
        """
        super().set_running(algo, data_stash, sel, verbosity)
        if data_stash is not None:
            data_stash[self.name]["plot_pars"] = self.plot_pars
        del self.plot_pars

    def unset_running(
        self,
        algo: Algorithm,
        data_stash: dict[str, dict[str, Any]] | None,
        sel: dict[str, Any] | None = None,
        verbosity: int = 0,
    ) -> None:
        """Restore this rose's original plotting options after execution.

        Parameters
        ----------
        algo
            Calculation algorithm.
        data_stash
            Owning stash, or ``None`` when the options were discarded.
        sel
            Engine state selection.
        verbosity
            Lifecycle verbosity.
        """
        super().unset_running(algo, data_stash, sel, verbosity)
        if data_stash is not None:
            self.plot_pars = data_stash[self.name].pop("plot_pars")

    def initialize(
        self,
        algo: Algorithm,
        loaded_data: LoadedData | None = None,
        force: bool = False,
        verbosity: int = 0,
    ) -> LoadedData:
        """Validate bins and initialize only fields needed by the histogram.

        Parameters
        ----------
        algo
            Algorithm supplying scientific point dependencies or farm fields.
        loaded_data
            Existing model data to extend, or ``None`` to create it.
        force
            Reinitialize an already initialized output.
        verbosity
            Initialization verbosity; zero is silent.

        Returns
        -------
        loaded_data
            Initialized output and dependency data.

        Raises
        ------
        ValueError
            If direction sectors or wind-speed bin edges are invalid.
        KeyError
            If the contraction is unknown.
        """
        bins = np.asarray(self.ws_bins, dtype=float)
        if (
            not isinstance(self.wd_sectors, (int, np.integer))
            or self.wd_sectors < 1
            or bins.ndim != 1
            or len(bins) < 2
            or np.any(np.isnan(bins))
            or np.any(bins[1:] <= bins[:-1])
        ):
            raise ValueError(
                f"{self.name}: Require positive sectors and increasing bins"
            )
        if self._contraction() not in (
            "frequency",
            "weights",
            "mean_no_weights",
            "sum_no_weights",
        ):
            raise KeyError(
                f"{self.name}: Unknown rose contraction '{self._contraction()}'"
            )
        if not self.use_points:
            self._fdata_variables = list(self._farm_variables())
        else:
            self.variables = list(self._farm_variables())
            if not self.initialized or force:
                self._point_models, self._point_parameters = (
                    algo._collect_point_models()
                )
        return super().initialize(algo, loaded_data, force, verbosity)

    def _contraction(self) -> str:
        """Select the configured frequency or field-bin reduction.

        Returns
        -------
        contraction
            ``frequency``, ``weights``, ``mean_no_weights`` or ``sum_no_weights``.
        """
        raise NotImplementedError

    def _farm_variables(self) -> tuple[str, ...]:
        """Select the state fields required by the configured histogram.

        Returns
        -------
        variables
            Unique speed and direction names, plus weights and the binned
            field when used by the contraction.
        """
        contraction = self._contraction()
        fields = [self.ws_var, self.wd_var]
        if contraction in ("frequency", "weights"):
            fields.append(FV.WEIGHT)
        if contraction != "frequency":
            fields.append(self.variable)
        return tuple(dict.fromkeys(fields))

    def calculate(  # type: ignore[override]
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData | None,
        model_results: Any,
        chunk_results: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Accumulate bin sums and denominators for one turbine or point.

        Parameters
        ----------
        algo
            Running algorithm supplying initialized scientific point models.
        mdata
            Chunk metadata and any loaded calculation points.
        fdata
            Farm-ordered fields or scientific inputs for point calculations.
        tdata
            Supplied target fields, or ``None`` for a farm run.
        model_results
            Scientific calculation returns; fields are read from data containers.
        chunk_results
            Shared result mapping to extend, or ``None`` to create it.

        Returns
        -------
        chunk_results
            Mapping with direction-by-speed bin sums and, for bin means,
            denominators. Only the selected turbine or point contributes.

        Raises
        ------
        KeyError
            If a required scientific field is unavailable.
        ValueError
            If point dependencies or field dimensions are invalid.
        """
        results = Dict() if chunk_results is None else chunk_results
        if not self.use_points:
            if mdata.chunki_points not in (None, 0):
                return results

            # Normalize the selected turbine before discarding sample identities.
            samples = self._samples(fdata, self.turbine, FC.TURBINE)
            payload: _Results = {
                "coords": {FC.TURBINE: np.asarray([fdata[FC.TURBINE][self.turbine]])},
                "data_vars": {
                    variable: ((FC.STATE, FC.TURBINE), values[:, None])
                    for variable, values in samples.items()
                },
                "attrs": {},
            }
            _normalize_farm_power(
                payload, algo, mdata.extra_data.get(FC.PREV_FARM_RESULTS)
            )
            samples = {
                variable: values[:, 0]
                for variable, (_, values) in payload["data_vars"].items()
            }
            results[self.var("data")] = self._histogram(samples)
            return results

        # Share point evaluation without returning the full point history.
        tdata = self._get_point_data(algo, mdata, fdata, tdata)
        index = tdata.target_index(self.point)
        if index is not None:
            results[self.var("data")] = self._histogram(
                self._samples(tdata, index, FC.TARGET)
            )
        return results

    def collect_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        new_chunk_results: Dict[str, Dict[tuple[int, int], Any]],
        collected_results: Dict[str, Any],
    ) -> None:
        """Collect only this rose's private bin accumulators."""
        key = self.var("data")
        if key in new_chunk_results:
            collected_results.setdefault(key, {}).update(new_chunk_results.pop(key))

    def _samples(
        self, data: FData | TData, index: int, dimension: str
    ) -> dict[str, np.ndarray]:
        """Select scalar state fields for one turbine or target.

        Parameters
        ----------
        data
            Chunk-local farm or target fields, read without mutation.
        index
            Local turbine or target position.
        dimension
            Selected entity dimension, ``FC.TURBINE`` or ``FC.TARGET``.

        Returns
        -------
        samples
            Required fields as ``(state,)`` arrays. Target-point data selects the
            first ``FC.TPOINT`` entry.

        Raises
        ------
        KeyError
            If a required field is missing.
        ValueError
            If its dimensions do not describe scalar state/entity samples.
        """
        samples = {}
        for variable in self._farm_variables():
            if variable not in data:
                raise KeyError(f"{self.name}: Missing rose field '{variable}'")
            dims = data.dims[variable]
            values = np.broadcast_to(data[variable], tuple(data.sizes[d] for d in dims))
            if dims == (FC.STATE,):
                samples[variable] = values
            elif dims in ((FC.STATE, dimension), (FC.STATE, dimension, FC.TPOINT)):
                selected = values[:, index]
                samples[variable] = selected[:, 0] if selected.ndim == 2 else selected
            else:
                raise ValueError(
                    f"{self.name}: Invalid dimensions {dims} for rose field '{variable}'"
                )
        return samples

    def _edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Construct centered direction sectors and configured speed-bin edges.

        Returns
        -------
        directions
            Direction edges in degrees, centered on north for the first sector.
        speeds
            Speed edges, with an infinite final edge for frequency outputs using ``add_inf``.
        """
        delta = 360 / self.wd_sectors
        speeds = tuple(self.ws_bins)
        if self._contraction() == "frequency" and self.add_inf and speeds[-1] != np.inf:
            speeds += (np.inf,)
        return (
            np.linspace(-delta / 2, 360 - delta / 2, self.wd_sectors + 1),
            np.asarray(speeds),
        )

    def _histogram(self, samples: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Accumulate additive bin numerators and global-mean denominators.

        Parameters
        ----------
        samples
            Selected speed, direction, weight and optional field arrays, all ``(state,)``.

        Returns
        -------
        histogram
            Direction-by-speed sums and optional ``weight`` arrays.
            No states are retained and no chunk-local normalization is performed.
        """
        direction, speed = self._edges()
        wd = np.full(samples[self.wd_var].shape, np.nan)
        np.remainder(
            samples[self.wd_var] - direction[0],
            360,
            out=wd,
            where=np.isfinite(samples[self.wd_var]),
        )
        wd += direction[0]
        ws = samples[self.ws_var]
        contraction = self._contraction()
        if contraction == "frequency":
            return {
                "sum": np.histogram2d(
                    wd, ws, (direction, speed), weights=100 * samples[FV.WEIGHT]
                )[0]
            }
        variable = samples[self.variable]
        weighted = contraction == "weights"
        weights = samples[FV.WEIGHT] if weighted else None
        directional_mean = contraction != "sum_no_weights" and (
            self.variable == self.wd_var
            or FV.amb2var.get(self.variable, self.variable) in _DIRECTIONS
        )
        if directional_mean:
            radians = np.deg2rad(variable)
            components = {"sin": np.sin(radians), "cos": np.cos(radians)}
        else:
            components = {"sum": variable}
        result = {}
        for key, values in components.items():
            if weights is not None:
                weighted_values = np.zeros_like(values, dtype=float)
                np.multiply(values, weights, out=weighted_values, where=weights != 0)
                values = weighted_values
            result[key] = np.histogram2d(wd, ws, (direction, speed), weights=values)[0]
        if contraction != "sum_no_weights":
            result["weight"] = np.histogram2d(
                wd, ws, (direction, speed), weights=weights
            )[0]
        return result

    def _sum_histograms(
        self, parts: list[dict[str, np.ndarray]]
    ) -> dict[str, np.ndarray]:
        """Sum compatible histogram components without normalizing local bins.

        Parameters
        ----------
        parts
            Nonempty sequence of histograms with identical component names and bin shapes.

        Returns
        -------
        histogram
            Independent arrays containing the elementwise sum of each component.

        Raises
        ------
        ValueError
            If no histogram parts are supplied.
        """
        if not parts:
            raise ValueError(f"{self.name}: No selected rose data")
        return {key: np.sum([part[key] for part in parts], axis=0) for key in parts[0]}

    def process(
        self, algo: Algorithm, data: Dataset, collected_results: Dict[str, Any]
    ) -> Any:
        """Return the assembled histogram unless a concrete rose renders it.

        Parameters
        ----------
        algo
            Executing algorithm.
        data
            Globally assembled histogram dataset.
        collected_results
            Run-local output buffers.

        Returns
        -------
        result
            Histogram dataset.
        """
        return data

    def finalize_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        collected_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Merge accumulators and normalize or render the global histogram.

        Parameters
        ----------
        algo
            Executing algorithm.
        n_chunks_states
            Total engine state chunks, each requiring the selected sample.
        n_chunks_targets
            Total engine target chunks.
        collected_results
            Run-local buffers, consumed by this output.

        Returns
        -------
        output_results
            A bin dataset or
            ``(axes, dataset)``. Denominator thresholds apply after global merging.

        Raises
        ------
        ValueError
            If the selected turbine or point is unavailable.
        """
        from xarray import Dataset

        chunks = collected_results.pop(self.var("data"), {})
        if {s for s, _ in chunks} != set(range(n_chunks_states)):
            raise ValueError(f"{self.name}: Selected rose point/turbine is unavailable")
        total = self._sum_histograms([chunks[key] for key in sorted(chunks)])
        direction, speed = self._edges()
        if "weight" in total:
            threshold = 1e-13 if self._contraction() == "weights" else 1
            denominator = np.where(total["weight"] < threshold, np.nan, total["weight"])
            values = (
                _angle(total["sin"] / denominator, total["cos"] / denominator)
                if "sin" in total
                else total["sum"] / denominator
            )
        else:
            values = total["sum"]
        frequency = self._contraction() == "frequency"
        name = "frequency" if frequency else self.variable
        wd_dim = (
            f"bin_{self.wd_var}"
            if not frequency and name == self.wd_var
            else self.wd_var
        )
        ws_dim = (
            f"bin_{self.ws_var}"
            if not frequency and name == self.ws_var
            else self.ws_var
        )
        data_vars: dict[str, Any] = {name: ((wd_dim, ws_dim), values)}
        if frequency:
            for variable, bins in ((self.wd_var, direction), (self.ws_var, speed)):
                data_vars[f"bin_min_{variable}"] = (variable, bins[:-1])
                data_vars[f"bin_max_{variable}"] = (variable, bins[1:])
        data = Dataset(
            data_vars=data_vars,
            coords={
                wd_dim: 0.5 * (direction[:-1] + direction[1:]),
                ws_dim: 0.5 * (speed[:-1] + speed[1:]),
            },
            attrs={f"{wd_dim}_bounds": direction, f"{ws_dim}_bounds": speed},
        )
        power_unit = (
            _power_unit(algo)
            if not frequency
            and FV.amb2var.get(self.variable, self.variable) in (FV.P, FV.CAP, FV.MAX_P)
            else None
        )
        _set_units(data, power_unit, {self.wd_var: wd_dim, self.ws_var: ws_dim})
        result = self.process(algo, data, collected_results)
        return Dict({self.get_result_key("result"): result}, _name="output_results")
