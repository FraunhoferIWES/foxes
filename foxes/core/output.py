"""Output model lifecycle, chunk result composition and file path helpers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from threading import current_thread, main_thread
from typing import TYPE_CHECKING, Any, Callable, cast
import pandas as pd
import numpy as np

from foxes.config import config, get_output_path
from foxes.utils import PandasFileHelper, new_instance, all_subclasses, Dict

from .data_calc_model import DataCalcModel

if TYPE_CHECKING:
    from xarray import Dataset
    from foxes.core.algorithm import Algorithm
    from foxes.core.data import FData, MData, TData
    from foxes.core.model import Model, LoadedData


def _require_main_thread(activity: str) -> None:
    if current_thread() is not main_thread():
        raise RuntimeError(f"{activity} must run on the main thread")


class Output(DataCalcModel):
    """Base contract for chunk-local output and unified calculation results.

    Engine workers call ``calculate`` on prepared NumPy data when required.
    Outputs with ``requires_chunk_calculation=False`` process supplied results
    through parent-side collection and finalization instead. The engine
    calls ``collect_results`` with ordered chunk payloads and ``finalize_results``
    after all chunks have been processed. Figure-producing outputs require the
    main thread for their parent-side lifecycle; workers handle numerical
    payloads only. Outputs share result mappings and must
    consume only their own pending keys. ``result_name_map`` changes final
    result keys without changing intermediate chunk or collected-result keys.

    Each output explicitly manages its own initialized results and data stash
    through the model lifecycle hooks.

    Configure input requirements, output paths and optional figure display.
    """

    def __init__(
        self,
        out_dir: str | Path | None = None,
        out_fname_fun: Callable[[Path], Path] | None = None,
        nofig: bool = False,
        mdata_variables: Sequence[str] | None = (),
        fdata_variables: list[str] | None = None,
        tdata_variables: list[str] | None = None,
        show: bool = False,
        image_only: bool = False,
        result_name_map: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        out_dir
            Output directory, resolved relative to the configured output path.
            ``None`` uses ``config.output_dir``. Missing directories are created.
        out_fname_fun
            Transform each filename before joining it to the output directory.
        nofig
            Disable image-producing outputs before initialization, including
            their point calculations and file creation. Numerical modes and
            writers remain enabled. Takes precedence over ``show``.
        mdata_variables
            Required model variables during ``calculate``; ``None`` requests all,
            and an empty sequence requests none. The sequence is copied.
        fdata_variables
            Required farm variables; ``None`` requests all. The list is copied.
        tdata_variables
            Required target variables; ``None`` requests all. The list is copied.
        show
            Display figures for plotting outputs during parent-side finalization.
            Display blocks until the windows close. Numerical results are
            unchanged, and figure creation does not itself enable display.
        image_only
            Mark numerical payloads used exclusively by downstream images.
            Such companion outputs are also disabled by ``nofig``.
        result_name_map
            Map default final result keys to caller-selected keys. Results not
            listed in the mapping keep their default keys. The mapping is copied.
        kwargs
            Additional parameters for ``DataCalcModel``.
        """
        # Resolve paths and copy input requirements for this output instance.
        super().__init__(**kwargs)
        self.out_dir = (
            get_output_path(out_dir) if out_dir is not None else config.output_dir
        )
        self.out_fname_fun = out_fname_fun
        self.nofig = nofig
        self.image_only = image_only
        self.show = show
        self._mdata_variables = (
            None if mdata_variables is None else list(mdata_variables)
        )
        self._fdata_variables = (
            None if fdata_variables is None else list(fdata_variables)
        )
        self._tdata_variables = (
            None if tdata_variables is None else list(tdata_variables)
        )

        # Own and validate final-key overrides without changing intermediate keys.
        if result_name_map is not None and not isinstance(result_name_map, dict):
            raise TypeError("Output: result_name_map must be a dict[str, str]")
        if result_name_map is not None and any(
            not isinstance(source, str)
            or not source
            or not isinstance(target, str)
            or not target
            for source, target in result_name_map.items()
        ):
            raise ValueError(
                "Output: result_name_map keys and values must be nonempty strings"
            )
        self._result_name_map = {} if result_name_map is None else dict(result_name_map)

    def get_result_key(self, result_name: str) -> str:
        """Return the configured final key for one default result key.

        Parameters
        ----------
        result_name
            The default key used by this output.

        Returns
        -------
        result_key
            The mapped key, or ``result_name`` when no override is configured.
        """
        return self._result_name_map.get(result_name, result_name)

    def _map_result_keys(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Apply final-key overrides, rejecting collisions rather than overwriting."""
        # Build a fresh mapping so remapping cannot discard another result silently.
        mapped: Dict[str, Any] = Dict(_name="output_results")

        # Map every returned result independently and reject duplicate destinations.
        for result_name, value in results.items():
            result_key = self.get_result_key(result_name)
            if result_key in mapped:
                raise ValueError(
                    f"{self.name}: Duplicate final output result key {result_key!r}"
                )
            mapped[result_key] = value
        return mapped

    def _creates_figures(self) -> bool:
        """Identify image-only work from this output's current configuration."""
        return self.image_only

    @property
    def requires_chunk_calculation(self) -> bool:
        """Whether processing supplied results requires chunk calculations.

        Returns
        -------
        required
            ``True`` by default. Override with ``False`` when initial results
            and parent-side finalization suffice. Scientific calculations still
            evaluate this output on every chunk regardless of this requirement.
        """
        return True

    def get_enabled_output(self, nofig: bool = False) -> Output | None:
        """Resolve this output before initialization and scientific calculation.

        Parameters
        ----------
        nofig
            Inherited figure suppression, combined with this output's flag.

        Returns
        -------
        output
            This instance, or ``None`` when figure suppression disables it.
            Numerical outputs remain enabled unless marked ``image_only``.
            This method does not mutate configuration or initialize models.
        """
        # Omit image-only requirements before requesting fields or point grids.
        return None if (nofig or self.nofig) and self._creates_figures() else self

    def _show_figures(self) -> None:
        """Display completed plots from finalization when explicitly enabled.

        Call after writing configured files and while any displayed animation
        remains referenced locally. Blocking display keeps animation playback
        alive without retaining figures or scientific data on the output model.
        """
        if self.show and not self.nofig:
            _require_main_thread(f"{self.name}: Figure display")
            import matplotlib.pyplot as plt

            plt.show(block=True)

    @property
    def mdata_variables(self) -> list[str] | None:
        """The required model variables.

        Returns
        -------
        variables
            Model variable names, or ``None`` to request all variables.
        """
        # Expose the requirements consumed by output preparation.
        return self._mdata_variables

    @property
    def fdata_variables(self) -> list[str] | None:
        """The required farm variables.

        Returns
        -------
        variables
            Farm variable names, or ``None`` to request all variables.
        """
        # Expose the requirements consumed by output preparation.
        return self._fdata_variables

    @property
    def tdata_variables(self) -> list[str] | None:
        """The required target variables.

        Returns
        -------
        variables
            Target variable names, or ``None`` to request all variables.
        """
        # Expose the requirements consumed by output preparation.
        return self._tdata_variables

    def output_coords(self) -> tuple[str, ...]:
        """
        Gets the coordinates of all output arrays

        Returns
        -------
        dims
            The coordinates of all output arrays

        """
        raise NotImplementedError

    def get_calc_points(self, algo: Algorithm) -> np.ndarray | None:
        """Return calculation locations when no target data is supplied.

        Parameters
        ----------
        algo
            Initialized algorithm supplying farm geometry and state information.

        Returns
        -------
        points
            Static coordinates shaped ``(n_points, 3)`` or state-dependent
            coordinates shaped ``(n_states, n_points, 3)``. ``None`` means
            no point calculation is requested.

        Notes
        -----
        The algorithm calls this hook before the output enters its running
        lifecycle. ``calc_farm`` passes the locations as run-owned model inputs
        for bounded point evaluation. ``calc_outputs`` forwards them to
        ``calc_points``. Neither calls this hook when consuming supplied targets.
        """
        return None

    def _get_calc_point_source(
        self, algo: Algorithm
    ) -> tuple[tuple[int, ...], np.ndarray, bool] | None:
        """Return the source path, locations and ambient setting."""
        points = self.get_calc_points(algo)
        return None if points is None else ((), points, self._calc_points_ambient)

    @property
    def _calc_points_ambient(self) -> bool:
        """Whether generated points should skip wakes by default."""
        return False

    def _prepare_farm_point_data(
        self, algo: Algorithm, mdata: MData, fdata: FData, outputs: Sequence[Output]
    ) -> Dict[str, Any] | None:
        """Prepare generated targets in chunk-local data before sibling outputs.

        Point sources can override this hook; the default does no calculation.

        Parameters
        ----------
        algo
            Running calculation algorithm.
        mdata
            Model chunk with the selected source's coordinates.
        fdata
            Farm fields for this state chunk.
        outputs
            Outputs in execution order.

        Returns
        -------
        results
            Completed worker results if all outputs could run blockwise, or
            ``None`` to continue normal execution.
        """
        return None

    def initialize(
        self,
        algo: Algorithm,
        loaded_data: LoadedData | None = None,
        force: bool = False,
        verbosity: int = 0,
    ) -> LoadedData:
        """
        Initialize the model.

        Parameters
        ----------
        algo
            The calculation algorithm.
        loaded_data
            Data that has already been loaded, to be extended by this function.
            Keys are "coords", a dict with entries ``dim_name_str -> dim_array``;
            "data_vars", a dict with entries ``name_str -> (dim_tuple, data_ndarray)``;
            and "extra_data", a dict with non-array additional data.
        force
            Overwrite existing data.
        verbosity
            The verbosity level, where 0 is silent.

        Returns
        -------
        loaded_data
            The loaded data, containing the keys "coords", "data_vars", and
            "extra_data".

        """
        # Create the requested output directory without changing global configuration.
        if not self.out_dir.is_dir():
            if algo.verbosity > 0:
                print(f"{type(self).__name__}: Creating output dir {self.out_dir}")
            self.out_dir.mkdir(parents=True)

        return super().initialize(algo, loaded_data, force=force, verbosity=verbosity)

    def calculate(  # type: ignore[override]
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData | None,
        model_results: Any,
        chunk_results: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Create or preserve the shared result mapping for one chunk.

        Overrides calculate output from prepared NumPy arrays rather than the
        variadic scientific-model inputs of ``DataCalcModel.calculate``.

        Parameters
        ----------
        algo
            The calculation algorithm
        mdata
            The model data
        fdata
            The farm data
        tdata
            The target data, or ``None`` for farm calculations.
        model_results
            Scientific calculation results, or ``None`` for output-only chunks.
        chunk_results
            Existing chunk results, keys are result object names

        Returns
        -------
        chunk_results
            The updated chunk results, keys are result object names

        """
        # Preserve existing output results when chaining multiple output models.
        if chunk_results is None:
            k = (mdata.chunki_states, mdata.chunki_points)
            chunk_results = Dict(_name=f"chunk_results_{k}")
        return chunk_results

    def get_initial_collected_results(
        self,
        algo: Algorithm,
        model_data: Dataset | None = None,
        farm_data: Dataset | None = None,
        point_data: Dataset | None = None,
        extra_data: dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Create parent-owned collected results before entering the running lifecycle.

        Parameters
        ----------
        algo
            Calculation algorithm.
        model_data
            Initial model dataset before engine subset selection.
        farm_data
            Initial farm dataset or previous farm results.
        point_data
            Initial target dataset, or ``None`` for farm calculations.
        extra_data
            Non-array model inputs.

        Returns
        -------
        collected_results
            Result-name keyed mapping, updated in place by parent-side collected
            results hooks. Overrides may transfer large initialized data into it before
            ``set_running()`` removes raw configuration from worker models.

        Raises
        ------
        RuntimeError
            If figure-producing output is requested outside the main thread.
        """
        if self._creates_figures():
            _require_main_thread(f"{self.name}: Figure output")
        return Dict(_name="collected_results")

    def collect_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        new_chunk_results: Dict[str, Dict[tuple[int, int], Any]],
        collected_results: Dict[str, Any],
    ) -> None:
        """
        Update collected results with latest new chunk results.

        Parameters
        ----------
        algo
            The algorithm
        n_chunks_states
            The number of state chunks
        n_chunks_targets
            The number of target chunks
        new_chunk_results
            New chunk results, keys are result object names.
            Values are dicts with keys (states_chunk_index, target_chunk_index).
            Remove handled keys from this mapping. Other outputs can receive
            the same payload objects, so do not mutate them in place.
        collected_results
            Overall collected results to be updated, keys are result object names

        """
        pass

    def finalize_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        collected_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Create final output results from collected results, after all chunks have been processed.

        Parameters
        ----------
        algo
            The algorithm
        n_chunks_states
            The number of state chunks
        n_chunks_targets
            The number of target chunks
        collected_results
            Overall collected results, keys are result object names

        Returns
        -------
        output_results
            The final result mapping, keys are result object names

        """
        return Dict(_name="output_results")

    def get_fpath(self, fname: str | Path) -> Path:
        """
        Gets the total file path

        Parameters
        ----------
        fname
            The file name

        Returns
        -------
        fpath
            The total file path

        """
        fnm = Path(fname)
        if self.out_fname_fun is not None:
            fnm = self.out_fname_fun(fnm)
        return self.out_dir / fnm if self.out_dir is not None else get_output_path(fnm)

    def write(
        self,
        file_name: str,
        data: pd.DataFrame,
        format_col2var: dict[str, str] | None = None,
        format_dict: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Writes data to file via pandas.

        The kwargs are forwarded to the underlying pandas writing function.

        Parameters
        ----------
        file_name
            The output file name
        data
            The data
        format_col2var
            Mapping from column names to foxes variables,
            for formatting
        format_dict
            Dictionary with format entries for columns, for example
            ``FV.P`` mapped to ``'{:.4f}'``. Note that the keys are foxes
            variables.

        """
        format_col2var = {} if format_col2var is None else format_col2var
        format_dict = {} if format_dict is None else format_dict
        fdict: dict[str, str] = {}
        for c in data.columns:
            v = format_col2var.get(c, c)
            if v in format_dict:
                fdict[c] = format_dict[v]
            elif v in PandasFileHelper.DEFAULT_FORMAT_DICT:
                fdict[c] = PandasFileHelper.DEFAULT_FORMAT_DICT[v]

        fpath = self.get_fpath(file_name)
        PandasFileHelper.write_file(data, fpath, fdict, **kwargs)

    @classmethod
    def print_models(cls) -> None:
        """
        Prints all model names.
        """
        names = sorted([scls.__name__ for scls in all_subclasses(cls)])
        for n in names:
            print(n)

    @classmethod
    def new(cls, output_type: str, *args: Any, **kwargs: Any) -> "Output":
        """
        Run-time output model factory.

        Parameters
        ----------
        output_type
            The selected derived class name
        args
            Additional parameters for the constructor
        kwargs
            Additional parameters for the constructor

        """
        return cast(Output, new_instance(cls, output_type, *args, **kwargs))


class OutputList(Output):
    """An ordered output chain with merged chunk input requirements.

    Configure an independent list of outputs.
    """

    def __init__(
        self,
        *args: Any,
        outputs: list[Output] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Parameters
        ----------
        args
            Additional parameters for the base class constructor
        outputs
            Outputs to execute in order, copied into an owned list.
            ``None`` creates an empty chain.
        kwargs
            Additional parameters for the base class
        """
        # Initialize common output options before collecting child requirements.
        super().__init__(*args, **kwargs)

        # Own the list so separate output chains cannot share mutable state.
        self._outputs = [] if outputs is None else list(outputs)
        self._update_variables()

    def _update_variables(self) -> None:
        """Combine child variable requirements, with ``None`` requesting all."""
        # Merge public requirements, including aggregation dependencies, in order.
        for vrs in ["_mdata_variables", "_fdata_variables", "_tdata_variables"]:
            v: list[str] | None = []
            for o in self._outputs:
                vrs0 = getattr(o, vrs[1:])
                if vrs0 is None:
                    v = None
                    break
                else:
                    v += vrs0
            if v is not None:
                v = list(dict.fromkeys(v))
            setattr(self, vrs, v)

    def get_enabled_output(self, nofig: bool = False) -> Output | None:
        """Resolve enabled children without mutating the configured chain.

        Parameters
        ----------
        nofig
            Inherited figure suppression, combined with this chain's flag.

        Returns
        -------
        output
            This chain when unchanged, a new chain with only enabled children,
            or ``None`` when no child remains. Suppression propagates through
            nested chains while numerical outputs remain enabled.
        """
        # Resolve children independently so image grids cannot affect other outputs.
        suppressed = nofig or self.nofig
        if suppressed and self.image_only:
            return None
        if not self.outputs:
            return self
        children = [output.get_enabled_output(suppressed) for output in self.outputs]
        enabled = [output for output in children if output is not None]
        if not enabled:
            return None
        if all(a is b for a, b in zip(children, self.outputs)):
            return self
        return OutputList(
            outputs=enabled,
            out_dir=self.out_dir,
            result_name_map=self._result_name_map,
        )

    @property
    def outputs(self) -> list[Output]:
        """
        The ordered child outputs.

        Returns
        -------
        outputs
            The owned list of output instances. Use ``add_output`` when adding
            a child so the combined variable requirements are recalculated.

        """
        # Expose the child order used by the engine output hooks.
        return self._outputs

    @property
    def requires_chunk_calculation(self) -> bool:
        """Whether any child requires chunks when processing supplied results.

        Returns
        -------
        required
            ``True`` if at least one child requires chunk calculation.
        """
        return any(output.requires_chunk_calculation for output in self.outputs)

    def get_calc_points(self, algo: Algorithm) -> np.ndarray | None:
        """Return the first calculation-point source requested by child outputs.

        Parameters
        ----------
        algo
            Initialized algorithm supplying farm geometry and state information.

        Returns
        -------
        points
            The first non-``None`` point source, shared by all point consumers.
            ``None`` if no child requests calculation points.
        """
        source = self._get_calc_point_source(algo)
        return None if source is None else source[1]

    def _get_calc_point_source(
        self, algo: Algorithm
    ) -> tuple[tuple[int, ...], np.ndarray, bool] | None:
        for index, output in enumerate(self.outputs):
            source = output._get_calc_point_source(algo)
            if source is not None:
                path, points, ambient = source
                return (index, *path), points, ambient
        return None

    def _prepare_farm_point_source(
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        path: tuple[int, ...],
        outputs: Sequence[Output],
    ) -> Dict[str, Any] | None:
        """Follow the run-local source path without changing child order."""
        source = self.outputs[path[0]]
        if len(path) == 1:
            return source._prepare_farm_point_data(algo, mdata, fdata, outputs)
        if isinstance(source, OutputList):
            return source._prepare_farm_point_source(
                algo, mdata, fdata, path[1:], outputs
            )
        raise RuntimeError(f"{self.name}: Invalid point source path {path}")

    def add_output(self, output: Output) -> None:
        """
        Add an output and recompute the combined input requirements.

        Parameters
        ----------
        output
            The output to be added

        """
        assert not self.initialized, (
            f"{self.name}: Cannot add output after initialization."
        )
        # Keep preparation requirements synchronized with the output chain.
        self._outputs.append(output)
        self._update_variables()

    def sub_models(self) -> list[Model]:
        """
        Return the list of all sub-models.

        Returns
        -------
        smdls
            All sub-models.

        """
        # Return child models for initialization and running-state propagation.
        return [output for output in self.outputs]

    def get_initial_collected_results(
        self,
        algo: Algorithm,
        model_data: Dataset | None = None,
        farm_data: Dataset | None = None,
        point_data: Dataset | None = None,
        extra_data: dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Create parent-owned collected results before entering the running lifecycle.

        Parameters
        ----------
        algo
            Calculation algorithm.
        model_data
            Initial model dataset before engine subset selection.
        farm_data
            Initial farm dataset or previous farm results.
        point_data
            Initial target dataset, or ``None`` for farm calculations.
        extra_data
            Non-array model inputs.

        Returns
        -------
        collected_results
            Result-name keyed mapping, updated in place by parent-side collected
            results hooks. Overrides may transfer large initialized data into it before
            ``set_running()`` removes raw configuration from worker models.
        """
        # Compose parent-owned data before any child enters its running lifecycle.
        results = super().get_initial_collected_results(
            algo,
            model_data=model_data,
            farm_data=farm_data,
            point_data=point_data,
            extra_data=extra_data,
        )
        for output in self.outputs:
            initial = output.get_initial_collected_results(
                algo,
                model_data=model_data,
                farm_data=farm_data,
                point_data=point_data,
                extra_data=extra_data,
            )
            duplicates = results.keys() & initial.keys()
            if duplicates:
                raise ValueError(
                    f"{self.name}: Duplicate initial collected result keys "
                    f"from '{output.name}': {sorted(duplicates)}"
                )
            # Preserve borrowed plain dictionaries and lists instead of wrapping them.
            dict.update(results, initial)
        return results

    def calculate(  # type: ignore[override]
        self,
        algo: Algorithm,
        mdata: MData,
        fdata: FData,
        tdata: TData | None,
        model_results: Any,
        chunk_results: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """
        The chunk based output calculation.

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
        tdata
            The target point data, or ``None`` for farm calculations.
        model_results
            Results from the scientific model, or ``None`` for output-only
            processing of supplied results. Parent-only children are skipped
            in that case, but retain their initialization and finalization.
        chunk_results
            Existing chunk results, keys are result object names

        Returns
        -------
        chunk_results
            The updated chunk results, keys are result object names

        """
        # Create one result mapping shared by all outputs in this chunk.
        chunk_results = super().calculate(
            algo=algo,
            mdata=mdata,
            fdata=fdata,
            tdata=tdata,
            model_results=model_results,
            chunk_results=chunk_results,
        )
        if tdata is None:
            path = mdata.extra_data.get(self.var("point_source"))
            if path is not None:
                results = self._prepare_farm_point_source(
                    algo, mdata, fdata, path, self.outputs
                )
                if results is not None:
                    chunk_results.update(results)
                    return chunk_results

        # Execute children in declaration order while retaining earlier payloads.
        for o in self.outputs:
            if model_results is None and not o.requires_chunk_calculation:
                continue
            chunk_results = o.calculate(
                algo=algo,
                mdata=mdata,
                fdata=fdata,
                tdata=tdata,
                model_results=model_results,
                chunk_results=chunk_results,
            )
        return chunk_results

    def collect_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        new_chunk_results: Dict[str, Dict[tuple[int, int], Any]],
        collected_results: Dict[str, Any],
    ) -> None:
        """Collect results in declaration order, then release handled keys.

        Parameters
        ----------
        algo
            The algorithm
        n_chunks_states
            The number of state chunks
        n_chunks_targets
            The number of target chunks
        new_chunk_results
            New results grouped by name and state/target chunk index. Each
            child sees the same payloads; removing a key in one child does not
            hide it from another. Keys handled by any child are removed after
            all children have collected the batch.
        collected_results
            Shared run-local results updated by the children.
        """
        handled: set[str] = set()
        for output in self.outputs:
            # Share the tiles, not each child's removal of pending keys.
            pending: Dict[str, Dict[tuple[int, int], Any]] = Dict()
            dict.update(pending, new_chunk_results)
            output.collect_results(
                algo,
                n_chunks_states,
                n_chunks_targets,
                pending,
                collected_results,
            )
            handled.update(new_chunk_results.keys() - pending.keys())
        for key in handled:
            del new_chunk_results[key]

    def finalize_results(
        self,
        algo: Algorithm,
        n_chunks_states: int,
        n_chunks_targets: int,
        collected_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Create final output results from collected results, after all chunks have been processed.

        Parameters
        ----------
        algo
            The algorithm
        n_chunks_states
            The number of state chunks
        n_chunks_targets
            The number of target chunks
        collected_results
            Overall collected results, keys are result object names

        Returns
        -------
        output_results
            The final result mapping, keys are result object names

        """
        # Assemble child results in declaration order without losing any results.
        results = super().finalize_results(
            algo,
            n_chunks_states,
            n_chunks_targets,
            collected_results,
        )
        for o in self.outputs:
            # Reject collisions before they can overwrite a sibling result.
            child_results = o.finalize_results(
                algo,
                n_chunks_states,
                n_chunks_targets,
                collected_results,
            )
            duplicates = results.keys() & child_results.keys()
            if duplicates:
                raise ValueError(
                    f"{self.name}: Duplicate output result keys {sorted(duplicates)}"
                )
            results.update(child_results)

        # Allow a chain-level mapping to rename any finalized child results.
        return self._map_result_keys(results)
