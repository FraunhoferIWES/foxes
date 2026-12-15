"""Backend parity, progress and cleanup for chunk-output execution."""

import io
import os
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.core import MData, Output
from foxes.engines.numpy import NumpyEngine
from foxes.engines.progress import CalculationProgress
from foxes.models.outputs import (
    FarmResultsOutput,
    FarmResultsChunkWriter,
    FarmResultsCountWriter,
    FlowPlots2D,
)
from foxes.utils import Dict


def _algorithm(algorithm="Downwind", n_turbines=2, **kwargs):
    # Reverse inflow direction and retain non-consecutive state labels.
    table = pd.DataFrame(
        {FV.WS: [7.0, 8.0, 9.0, 10.0], FV.WD: [90.0, 270.0, 90.0, 270.0]},
        index=[1, 3, 5, 9],
    )
    states = foxes.input.states.StatesTable(
        table,
        output_vars=[FV.WS, FV.WD, FV.TI, FV.RHO],
        fixed_vars={FV.TI: 0.08, FV.RHO: 1.225},
    )
    farm = foxes.WindFarm()
    for ti in range(n_turbines):
        farm.add_turbine(
            foxes.Turbine(xy=[600.0 * ti, 0.0], turbine_models=["NREL5MW"]),
            verbosity=0,
        )
    return getattr(foxes.algorithms, algorithm)(
        farm,
        states,
        rotor_model="centre",
        wake_models=["Jensen_linear_k007"],
        verbosity=0,
        **kwargs,
    )


@pytest.mark.parametrize("backend", ["numpy", "single", "threads", "process"])
@pytest.mark.parametrize("algorithm", ["Downwind", "Iterative"])
@pytest.mark.parametrize("n_procs", [2, 3])
def test_engine_progress_uses_algorithm_operation(backend, capsys, algorithm, n_procs):
    # Farm and point launch boundaries supply stable upstream operation labels.
    algo = _algorithm(algorithm)
    with foxes.Engine.new(
        backend, n_procs=n_procs, chunk_size_states=2, verbosity=1, progress_bar=False
    ) as engine:
        farm_results = algo.calc_farm(outputs="farm_results_all")
        algo.calc_points(farm_results, np.array([[800.0, 0.0, 90.0]]))
        name = engine.name
        execution = (
            "a loop over chunks"
            if backend in ("numpy", "single")
            else f"{engine.n_workers} worker{'s' if engine.n_workers != 1 else ''}"
        )
    captured = capsys.readouterr()
    stderr = captured.err
    assert (
        f"{name}: Calculating 4 states for 2 turbines using {execution}" in captured.out
    )
    assert (
        f"{name}: Calculating data at 1 points for 4 states using {execution}"
        in captured.out
    )
    for operation in ("calc_farm", "calc_points"):
        label = f"{name} [{algorithm}.{operation}]"
        assert f"{label}: Starting" in stderr
        assert f"{label}: Finished" in stderr
    assert "_instance" not in stderr


@pytest.mark.parametrize("progress_label", [None, "custom.operation"])
def test_direct_engine_progress_label(monkeypatch, capsys, progress_label):
    # Bypass only the algorithm label injection to exercise direct engine calls.
    from foxes.core.engine import launch_parallel_calc

    def launch(self, *args, **kwargs):
        return launch_parallel_calc(
            self, *args, progress_label=progress_label, **kwargs
        )

    monkeypatch.setattr(foxes.core.Algorithm, "_launch_parallel_farm_calc", launch)
    with foxes.Engine.new("numpy", verbosity=1, progress_bar=False):
        _algorithm().calc_farm()
    expected = "FarmDataModelList" if progress_label is None else progress_label
    assert f"NumpyEngine [{expected}]: Finished" in capsys.readouterr().err


@pytest.mark.parametrize("points", [False, True])
def test_numpy_progress_advances_before_the_next_chunk(monkeypatch, points):
    algo = _algorithm()
    with foxes.Engine.new("single", verbosity=0):
        farm = algo.calc_farm(outputs="farm_results_all")

    completed, submitted = [], []
    original_update = CalculationProgress.update
    original_submit = NumpyEngine.submit

    def update(self):
        original_update(self)
        completed.append(self.completed)

    def submit(self, *args, **kwargs):
        assert len(completed) == len(submitted)
        result = original_submit(self, *args, **kwargs)
        submitted.append(result)
        return result

    monkeypatch.setattr(CalculationProgress, "update", update)
    monkeypatch.setattr(NumpyEngine, "submit", submit)
    with foxes.Engine.new(
        "numpy", chunk_size_states=1, chunk_size_points=1, verbosity=0
    ):
        if points:
            algo.calc_points(farm, np.array([[800.0, 0.0, 90.0], [1000.0, 0.0, 90.0]]))
        else:
            algo.calc_farm()
    assert completed == list(range(1, (8 if points else 4) + 1))


def test_explicit_chunk_sizes_cap_uneven_state_and_target_axes():
    engine = foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=4, verbosity=0
    )
    states, targets = engine.calc_chunk_sizes(5, 13)
    np.testing.assert_array_equal(states, [1, 2, 2])
    np.testing.assert_array_equal(targets, [3, 3, 3, 4])
    _, farm_targets = engine.calc_chunk_sizes(5, 0)
    np.testing.assert_array_equal(farm_targets, [0])


def test_automatic_large_point_run_balances_both_axes():
    engine = foxes.Engine.new(
        "threads",
        n_procs=3,
        chunk_size_states=None,
        chunk_size_points=None,
        verbosity=0,
    )
    states, targets = engine.calc_chunk_sizes(8, 1001)
    assert states.sum() == 8 and targets.sum() == 1001
    assert len(states) > 2 and len(targets) == 2
    assert max(states) * max(targets) <= 1001


def test_ordered_collection_updates_progress_before_later_tasks_finish():
    first_collected = Event()
    engine = foxes.Engine.new("threads", n_procs=3, verbosity=0)
    calculation = engine._create_calculation({})
    calculation.n_chunks_states = 2
    calculation.n_chunks_targets = 1

    def later_chunk():
        assert first_collected.wait(5), "Progress waited for the whole batch"
        return {"probe": 2}, {}

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {
            (0, 0): executor.submit(lambda: ({"probe": 1}, {})),
            (1, 0): executor.submit(later_chunk),
        }
        engine._collect_results(
            calculation, _algorithm(), None, futures, first_collected.set
        )
    assert futures == {}
    assert calculation.chunk_results["probe"] == {(0, 0): 1, (1, 0): 2}


@pytest.mark.parametrize("fail_head", [False, True])
def test_rolling_queue_refills_before_head_and_bounds_unmerged_chunks(
    monkeypatch, fail_head
):
    algo = _algorithm()
    with foxes.Engine.new("single", verbosity=0):
        farm = algo.calc_farm(outputs="farm_results_all")

    engine = foxes.Engine.new(
        "threads", n_procs=3, chunk_size_states=1, chunk_size_points=1, verbosity=0
    )
    points = np.array([[800.0, 0.0, 90.0], [1000.0, 0.0, 90.0]])
    keys = [(s, t) for s in range(4) for t in range(2)]
    submitted, merged, awaited = {}, [], []
    head = Future()
    original_wait = engine._wait_for_completed
    original_collect = engine._collect_chunk_result

    def payload(key):
        return None, {"queue-test": {"last": key}}

    def submit(*args, chunk_key, **kwargs):
        future = head if chunk_key == keys[0] else Future()
        if future is not head:
            future.set_result(payload(chunk_key))
        submitted[chunk_key] = future
        assert len(submitted) - len(merged) <= 6
        return future

    def wait(futures):
        if futures == {head} and not head.done():
            assert list(submitted) == keys[:6] and not merged
            if fail_head:
                head.set_exception(ValueError("synthetic head failure"))
            else:
                head.set_result(payload(keys[0]))
        return original_wait(futures)

    def await_result(future):
        assert future.done(), "Waiting on the head before refilling the queue"
        awaited.append(future)
        return future.result()

    def collect(calculation, algo, output, key, result):
        original_collect(calculation, algo, output, key, result)
        merged.append(calculation.new_chunk_store["queue-test"]["last"])

    monkeypatch.setattr(engine, "submit", submit)
    monkeypatch.setattr(engine, "_wait_for_completed", wait)
    monkeypatch.setattr(engine, "await_result", await_result)
    monkeypatch.setattr(engine, "_collect_chunk_result", collect)
    with engine:
        if fail_head:
            with pytest.raises(ValueError, match="synthetic head failure"):
                algo.calc_points(farm, points, outputs=None)
            assert not merged
            assert list(submitted) == keys[:6]
        else:
            algo.calc_points(farm, points, outputs=None)
            assert merged == keys
    assert awaited == list(submitted.values())


@pytest.mark.parametrize(
    "backend",
    [
        "default",
        "single",
        "numpy",
        "threads",
        "process",
        "multiprocess",
        "dask",
        "local_cluster",
        "ray",
        "mpi",
    ],
)
def test_farm_and_point_output_backend_parity(backend):
    # External runtimes are opt-in so the default suite needs no cluster services.
    if (
        backend in ("ray", "mpi")
        and os.environ.get("FOXES_TEST_CLUSTER_ENGINES") != "1"
    ):
        pytest.skip(
            "Set FOXES_TEST_CLUSTER_ENGINES=1 to test installed Ray/MPI runtimes"
        )

    # Optional engines remain optional in a base test environment.
    module = {
        "multiprocess": "multiprocess",
        "dask": "dask",
        "local_cluster": "distributed",
        "ray": "ray",
        "mpi": "mpi4py",
    }.get(backend)
    if module is not None:
        pytest.importorskip(module)

    # Compare both chunk axes and previous farm data against synchronous execution.
    points = np.array([[800.0, 0.0, 90.0], [1000.0, 0.0, 90.0], [1200.0, 0.0, 90.0]])
    reference_algo = _algorithm()
    with foxes.Engine.new("single", verbosity=0):
        reference = reference_algo.calc_farm(outputs="farm_results_all")
        point_reference = reference_algo.calc_points(reference, points)
    options = (
        {"cluster_pars": {"dashboard_address": None}}
        if backend == "local_cluster"
        else {}
    )
    with foxes.Engine.new(
        backend,
        n_procs=3,
        chunk_size_states=1,
        chunk_size_points=1,
        verbosity=0,
        **options,
    ):
        algo = _algorithm()
        results = algo.calc_farm(outputs="farm_results_all")
        if backend in (
            "process",
            "multiprocess",
            "dask",
            "local_cluster",
            "ray",
            "mpi",
        ):
            assert algo.chunk_store
            assert all(
                FC.ROTOR_POINTS not in cache for cache in algo.chunk_store.values()
            )
        point_results = algo.calc_points(results, points)
        assert algo.calc_farm(outputs=None) == {}
    xr.testing.assert_allclose(results, reference)
    xr.testing.assert_allclose(point_results, point_reference)


class _RotorCacheOutput(FarmResultsOutput):
    def calculate(self, algo, mdata, fdata, tdata, model_results, chunk_results=None):
        points = algo.get_from_chunk_store(FC.ROTOR_POINTS, mdata)
        algo.add_to_chunk_store("rotor_height", points[:, 0, 0, 2], (FC.STATE,), mdata)
        return super().calculate(
            algo, mdata, fdata, tdata, model_results, chunk_results
        )


@pytest.mark.parametrize(
    "algorithm, finalize",
    [
        ("Downwind", True),
        ("Downwind", False),
        ("Iterative", True),
    ],
)
def test_farm_workers_retain_only_needed_rotor_cache(algorithm, finalize):
    algo = _algorithm(algorithm)
    rotor_fields = {FC.ROTOR_POINTS, FC.ROTOR_WEIGHTS, FC.AMB_ROTOR_RES, FC.WEIGHT_RES}
    with foxes.Engine.new("process", n_procs=2, chunk_size_states=2, verbosity=0):
        algo.calc_farm(outputs=_RotorCacheOutput(), finalize=finalize)
        if not finalize:
            # A later finalized run must not invalidate previously retained entries.
            algo.calc_farm(outputs=_RotorCacheOutput(), finalize=True)

    assert len(algo.chunk_store) == 2
    expected_fields = set() if algorithm == "Downwind" and finalize else rotor_fields
    for cache in algo.chunk_store.values():
        assert rotor_fields.intersection(cache) == expected_fields
        assert rotor_fields.intersection(cache["dims"]) == expected_fields
        np.testing.assert_array_equal(cache["rotor_height"], [90.0, 90.0])


@pytest.mark.parametrize("backend", ["numpy", "single", "threads", "process"])
def test_output_processing_does_not_replace_later_point_inputs(backend):
    # Reusing full farm results must not override a later selected point run.
    algo = _algorithm()
    points = np.array([[300.0, 0.0, 90.0], [900.0, 0.0, 90.0]])
    with foxes.Engine.new(
        backend,
        n_procs=2,
        chunk_size_states=2,
        chunk_size_points=1,
        verbosity=0,
    ):
        farm = algo.calc_farm(outputs="farm_results_all")
        expected = algo.calc_points(farm, points, states_sel=[9, 1])
        algo.calc_outputs(
            outputs=FarmResultsOutput(variables=[FV.P], aggregate_states=True),
            farm_results=farm,
        )
        actual = algo.calc_points(farm, points, states_sel=[9, 1])
    xr.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("backend", ["numpy", "single", "threads", "process"])
@pytest.mark.parametrize("states_sel", [None, [9, 1]])
def test_iterative_history_does_not_replace_point_inputs(backend, states_sel):
    algo = _algorithm("Iterative")
    reference = _algorithm()
    points = np.array([[300.0, 0.0, 90.0], [900.0, 0.0, 90.0]])
    with foxes.Engine.new(
        backend,
        n_procs=2,
        chunk_size_states=2,
        chunk_size_points=1,
        verbosity=0,
    ):
        farm = algo.calc_farm(outputs="farm_results_all")
        expected = reference.calc_points(farm, points, states_sel=states_sel)
        actual = algo.calc_points(farm, points, states_sel=states_sel)
        xr.testing.assert_allclose(actual, expected)

        # Explicit source changes must take precedence over convergence history.
        farm[FV.CT] = xr.zeros_like(farm[FV.CT])
        expected = reference.calc_points(farm, points, states_sel=states_sel)
        actual = algo.calc_points(farm, points, states_sel=states_sel)
        xr.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("backend", ["numpy", "single", "threads", "process"])
@pytest.mark.parametrize("algorithm", ["Downwind", "Iterative"])
def test_streamline_cache_preserves_source_turbines(backend, algorithm):
    algo = _algorithm(
        algorithm, n_turbines=3, wake_frame="streamlines_100", max_wake_length_km=1.0
    )
    reference = _algorithm(algorithm, n_turbines=3, max_wake_length_km=1.0)
    points = np.array([[-300.0, 0.0, 90.0], [300.0, 0.0, 90.0], [900.0, 0.0, 90.0]])
    with foxes.Engine.new(
        backend,
        n_procs=2,
        chunk_size_states=2,
        chunk_size_points=1,
        verbosity=0,
    ):
        # Uniform directions give straight streamlines and a geometric reference.
        expected_farm = reference.calc_farm(outputs="farm_results_all")
        farm = algo.calc_farm(outputs="farm_results_all")
        xr.testing.assert_allclose(farm, expected_farm)
        expected = reference.calc_points(expected_farm, points, states_sel=[9, 1])
        actual = algo.calc_points(farm, points, states_sel=[9, 1])
        xr.testing.assert_allclose(actual, expected)


class _SeededOutput(Output):
    def __init__(self, failure=None, **kwargs):
        # Constructor data must survive execution without travelling on the model.
        super().__init__(fdata_variables=[], **kwargs)
        self.payload = np.array([4.0, 7.0])
        self.initial_results = Dict(seed=self.payload, chunks=0)
        self.failure = failure

    def get_initial_collected_results(self, algo, **kwargs):
        assert self.initialized and not self.running
        return self.initial_results

    def set_running(self, algo, data_stash, sel=None, verbosity=0):
        super().set_running(algo, data_stash, sel, verbosity)
        data_stash[self.name]["payload"] = self.payload
        data_stash[self.name]["initial_results"] = self.initial_results
        del self.payload, self.initial_results

    def unset_running(self, algo, data_stash, sel=None, verbosity=0):
        super().unset_running(algo, data_stash, sel, verbosity)
        self.payload = data_stash[self.name].pop("payload")
        self.initial_results = data_stash[self.name].pop("initial_results")

    def calculate(self, algo, mdata, fdata, tdata, model_results, chunk_results=None):
        assert self.running and algo.running and not hasattr(self, "payload")
        assert not hasattr(self, "initial_results")
        if self.failure == "worker":
            raise ValueError("synthetic worker failure")
        results = super().calculate(
            algo, mdata, fdata, tdata, model_results, chunk_results
        )
        results["seeded_chunks"] = 1
        return results

    def collect_results(
        self,
        algo,
        n_chunks_states,
        n_chunks_targets,
        new_chunk_results,
        collected_results,
    ):
        collected_results["chunks"] += sum(
            new_chunk_results.pop("seeded_chunks").values()
        )

    def finalize_results(
        self, algo, n_chunks_states, n_chunks_targets, collected_results
    ):
        assert (
            self.running
            and collected_results["chunks"] == n_chunks_states * n_chunks_targets
        )
        if self.failure == "finalize":
            raise ValueError("synthetic finalize failure")
        if "check_options" in collected_results:
            collected_results["check_options"](collected_results["options"])
        return Dict(
            seed=collected_results["seed"],
            chunks=collected_results["chunks"],
            finalized=True,
        )


@pytest.mark.parametrize(
    "backend", ["default", "single", "numpy", "threads", "process"]
)
@pytest.mark.parametrize("composed", [False, True])
def test_initial_results_survive_collection_and_delegation(tmp_path, backend, composed):
    # Seeded mappings and constructor data retain their identity in the parent.
    output = _SeededOutput(out_dir=tmp_path)
    payload = output.payload
    outputs = [output, FarmResultsOutput()] if composed else output
    algo = _algorithm()
    with foxes.Engine.new(backend, n_procs=2, chunk_size_states=2, verbosity=0):
        results = algo.calc_farm(outputs=outputs, ret_dict=True)
    assert results["seed"] is payload
    assert results["finalized"] and results["chunks"] > 0
    assert output.payload is payload and not output.running and not algo.running
    assert results is not output.initial_results
    assert "finalized" not in output.initial_results


@pytest.mark.parametrize("delegate", ["single", "process"])
def test_default_hooks_preserve_initial_results(tmp_path, monkeypatch, delegate):
    # Route launch through DefaultEngine itself, not its active process delegate.
    output = _SeededOutput(out_dir=tmp_path)
    algo = _algorithm()
    with foxes.Engine.new("default", n_procs=2, verbosity=0) as engine:
        monkeypatch.setattr(engine, "_select_engine_name", lambda **kwargs: delegate)
        monkeypatch.setattr("foxes.core.engine.get_engine", lambda error=True: engine)
        results = algo.calc_farm(outputs=output, ret_dict=True)
    assert results is not output.initial_results
    assert results["finalized"] and results["seed"] is output.payload
    assert not output.running and not algo.running


def test_duplicate_initial_results_fail_before_starting_outputs(tmp_path):
    # Composed outputs must not silently overwrite initialized parent data.
    outputs = [_SeededOutput(out_dir=tmp_path), _SeededOutput(out_dir=tmp_path)]
    algo = _algorithm()
    with foxes.Engine.new("numpy", verbosity=0):
        with pytest.raises(ValueError, match="Duplicate initial collected result keys"):
            algo.calc_farm(outputs=outputs)
    assert all(not output.running and hasattr(output, "payload") for output in outputs)
    assert not algo.running


def test_composed_initial_results_preserve_borrowed_plain_containers(tmp_path):
    output = _SeededOutput(out_dir=tmp_path)
    options = {"labels": ["wind speed"]}
    checked = []

    def check_options(collected_options):
        assert collected_options is options
        checked.append(True)

    dict.update(output.initial_results, options=options, check_options=check_options)
    algo = _algorithm()
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        results = algo.calc_farm(outputs=[output, FarmResultsOutput()], ret_dict=True)
    assert checked == [True]
    assert set(results) == {"seed", "chunks", "finalized", FC.FARM_RESULTS}


@pytest.mark.parametrize("backend", ["numpy", "process"])
def test_point_output_preserves_shared_state_lifecycle(tmp_path, backend):
    # Output point models share states already running under the algorithm stash.
    algo = _algorithm()
    output = FlowPlots2D(
        out_dir=tmp_path, plot=False, grid_pars={"n_img_points": (2, 2)}
    )
    with foxes.Engine.new(backend, n_procs=2, chunk_size_states=2, verbosity=0):
        farm = algo.calc_farm(outputs="farm_results_all")
        results = algo.calc_outputs(outputs=output, farm_results=farm, ret_dict=True)
        assert results and not algo.states.running
        assert not output.running and not algo.running
        algo.calc_farm()


@pytest.mark.parametrize("backend", ["default", "numpy", "threads", "process"])
@pytest.mark.parametrize("failure", ["setup", "worker", "finalize"])
def test_output_failure_restores_configuration_and_cache(
    tmp_path, monkeypatch, backend, failure
):
    # Every error boundary must preserve the engine-owned restoration contract.
    output = _SeededOutput(failure=failure, out_dir=tmp_path)
    payload = output.payload
    algo = _algorithm()
    cache = algo.chunk_store
    with foxes.Engine.new(backend, n_procs=2, chunk_size_states=2, verbosity=0):
        if failure == "setup":

            def fail_setup(*args, **kwargs):
                raise ValueError("synthetic setup failure")

            monkeypatch.setattr(foxes.Engine, "_prepare_calculation_inputs", fail_setup)
        with pytest.raises(ValueError, match=f"synthetic {failure} failure"):
            algo.calc_farm(outputs=output, finalize=False)
        assert algo.chunk_store is cache
        assert output.payload is payload and not output.running and not algo.running


def test_chunk_store_selection_allows_concurrent_chunk_insertion(monkeypatch):
    # Reuse a larger cached state chunk for a smaller calculation.
    algo = _algorithm()
    full = MData(
        {FC.STATE: np.array([1, 3, 5, 9])},
        dims={FC.STATE: (FC.STATE,)},
        states_i0=0,
        chunki_states=0,
        chunki_points=0,
    )
    algo.add_to_chunk_store("cached", np.array([10, 30, 50, 90]), (FC.STATE,), full)
    subset = MData(
        {FC.STATE: np.array([1, 9])},
        dims={FC.STATE: (FC.STATE,)},
        chunki_states=0,
        chunki_points=0,
    )

    # Insert another chunk exactly while the reader matches cached state labels.
    reading, inserted = Event(), Event()
    intersect = np.intersect1d

    def match_states(*args, **kwargs):
        # Release the writer only after cache traversal has started.
        reading.set()
        assert inserted.wait(timeout=5)
        return intersect(*args, **kwargs)

    def add_chunk():
        # New chunks may appear while another worker reads an existing chunk.
        assert reading.wait(timeout=5)
        algo.chunk_store[(1, 0)] = {}
        inserted.set()

    # A stable traversal must retain the selected values without copying arrays.
    monkeypatch.setattr(np, "intersect1d", match_states)
    with ThreadPoolExecutor(max_workers=1) as pool:
        writer = pool.submit(add_chunk)
        values = algo.get_from_chunk_store("cached", subset)
        writer.result(timeout=5)
    np.testing.assert_array_equal(values, [10, 90])


@pytest.mark.parametrize("algorithm", ["Iterative", "Sequential"])
def test_iterative_algorithms_use_explicit_output_models(algorithm):
    # Intermediate downwind data must remain independent of final selections.
    algo = _algorithm(algorithm)
    with foxes.Engine.new("single", verbosity=0):
        if algorithm == "Sequential":
            results = xr.concat(list(algo), dim=FC.STATE)
        else:
            results = algo.calc_farm(outputs=FarmResultsOutput(variables=[FV.P]))
    assert results.sizes[FC.STATE] == 4
    assert FV.P in results
    assert np.isfinite(results[FV.P]).all()


@pytest.mark.parametrize("mode", [True, False, None])
@pytest.mark.parametrize("verbosity", [0, 1])
def test_redirected_progress_is_bounded_and_newline_only(mode, verbosity):
    # Logs get bounded snapshots, never terminal cursor controls.
    stream = io.StringIO()
    progress = CalculationProgress("test", 101, mode, verbosity, stream=stream)
    for _ in range(101):
        progress.update()
    progress.close()
    text = stream.getvalue()
    if mode is None or verbosity == 0:
        assert text == ""
    else:
        assert "\r" not in text and "\x1b" not in text
        assert len(text.splitlines()) <= 12
        assert "Finished 101/101 chunks (100%)" in text


def test_progress_failure_never_reports_success():
    # Finalization failures must remain failures even after every chunk completed.
    stream = io.StringIO()
    progress = CalculationProgress("test", 1, False, 1, stream=stream)
    progress.update()
    progress.close(error=True)
    assert "Failed" in stream.getvalue()
    assert "Finished" not in stream.getvalue()


@pytest.mark.parametrize("notebook", [False, True])
def test_interactive_progress_closes_on_failure(monkeypatch, notebook):
    # Select a bar for either an interactive terminal or a live notebook kernel.
    events = []
    options = {}
    bar = SimpleNamespace(
        update=lambda value: events.append(value),
        set_description=lambda value: events.append(value),
        close=lambda: events.append("closed"),
    )
    monkeypatch.setattr("foxes.engines.progress._in_notebook", lambda: notebook)

    def create_bar(**kwargs):
        # Preserve automatic encoding detection rather than forcing ASCII output.
        options.update(kwargs)
        return bar

    monkeypatch.setattr("tqdm.auto.tqdm", create_bar)
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: not notebook)
    progress = CalculationProgress("test", 1, True, 1, stream=stream)
    progress.update()
    progress.close(error=True)
    assert events == [1, "test - failed", "closed"]
    assert options["ascii"] is None


def test_nested_engine_rejection_preserves_active_engine():
    # A rejected entry must not allocate a pool or clear another engine's slot.
    with foxes.Engine.new("numpy", verbosity=0) as active:
        with pytest.raises(ValueError, match="already set"):
            with foxes.Engine.new("process", n_procs=2, verbosity=0):
                pytest.fail("Nested engine unexpectedly entered")
        assert foxes.get_engine() is active
    assert foxes.get_engine(error=False) is None


@pytest.mark.parametrize(
    "backend",
    ["single", "numpy", "threads", "process", "multiprocess", "dask", "local_cluster"],
)
@pytest.mark.parametrize("split", ["chunks", "count"])
def test_output_files_are_complete_before_engine_returns(tmp_path, backend, split):
    # Avoid requiring the aggregate engines extra for the ordinary test suite.
    module = {
        "multiprocess": "multiprocess",
        "dask": "dask",
        "local_cluster": "distributed",
    }.get(backend)
    if module is not None:
        pytest.importorskip(module)

    # Output models own worker writes and parent-submitted buffered file jobs.
    algo = _algorithm()
    options = (
        {"cluster_pars": {"dashboard_address": None}}
        if backend == "local_cluster"
        else {}
    )
    writer = FarmResultsChunkWriter if split == "chunks" else FarmResultsCountWriter
    split_pars = {} if split == "chunks" else {"n_states_per_file": 3}
    output = writer(
        base_name="power",
        variables=[FV.P],
        out_dir=tmp_path,
        write_nc_pars={"nc_engine": "h5netcdf", "verbosity": 0},
        **split_pars,
    )
    with foxes.Engine.new(
        backend,
        n_procs=3,
        chunk_size_states=2,
        verbosity=0,
        **options,
    ):
        assert algo.calc_farm(outputs=output) == {}
        datasets = []
        for path in sorted(tmp_path.glob("power_*.nc")):
            with xr.open_dataset(path) as dataset:
                datasets.append(dataset.load())
        expected_sizes = (
            [3, 1] if split == "count" else [4] if backend == "single" else [2, 2]
        )
        assert [dataset.sizes[FC.STATE] for dataset in datasets] == expected_sizes
        np.testing.assert_array_equal(
            np.concatenate([dataset[FC.STATE] for dataset in datasets]),
            [1, 3, 5, 9],
        )
        assert all(FV.P in dataset for dataset in datasets)


class _FailingOutput(FarmResultsOutput):
    def finalize_results(self, *args, **kwargs):
        # Fail after workers finish, proving success is not reported prematurely.
        raise OSError("synthetic finalization failure")


def test_interval_writers_share_a_bounded_batch_on_the_engine(tmp_path, monkeypatch):
    from foxes.models.outputs import farm_results_writers

    workers = Barrier(3, timeout=5)
    written = []
    batches = []

    def write(path, *args):
        if path.stem.startswith("first") and not path.stem.endswith("000003"):
            workers.wait()
        written.append(path.name)

    monkeypatch.setattr(farm_results_writers, "_data_to_nc", write)
    outputs = [
        FarmResultsCountWriter("first", 1, out_dir=tmp_path),
        FarmResultsCountWriter("second", 4, out_dir=tmp_path),
    ]
    with foxes.Engine.new(
        "threads", n_procs=4, chunk_size_states=1, verbosity=0
    ) as engine:
        await_results = engine.await_results

        def await_batch(futures):
            batches.append(len(futures))
            return await_results(futures)

        monkeypatch.setattr(engine, "await_results", await_batch)
        assert _algorithm().calc_farm(outputs=outputs) == {}
        assert batches == [3, 2]
        assert sorted(written) == [
            "first_000000.nc",
            "first_000001.nc",
            "first_000002.nc",
            "first_000003.nc",
            "second_000000.nc",
        ]


def test_failed_finalization_drains_pending_interval_writes(tmp_path, monkeypatch):
    from foxes.models.outputs import farm_results_writers

    write_result = object()
    awaited = []
    monkeypatch.setattr(farm_results_writers, "_data_to_nc", lambda *args: write_result)
    writer = FarmResultsCountWriter("power", 4, out_dir=tmp_path)
    with foxes.Engine.new(
        "threads", n_procs=3, chunk_size_states=2, verbosity=0
    ) as engine:
        await_result = engine.await_result

        def await_task(future):
            result = await_result(future)
            if result is write_result:
                awaited.append(result)
            return result

        monkeypatch.setattr(engine, "await_result", await_task)
        with pytest.raises(OSError, match="synthetic finalization failure"):
            _algorithm().calc_farm(outputs=[_FailingOutput(), writer])
        assert awaited == [write_result]


def test_finalization_failure_closes_progress_and_releases_engine(capsys):
    # Output failures must propagate while the parent cleans up its display.
    algo = _algorithm()
    with pytest.raises(OSError, match="synthetic finalization failure"):
        with foxes.Engine.new("threads", n_procs=3, verbosity=1, progress_bar=False):
            algo.calc_farm(outputs=_FailingOutput())
    text = capsys.readouterr().err
    assert "Failed" in text
    assert "Finished" not in text
    assert "ThreadsEngine [Downwind.calc_farm]" in text
    assert foxes.get_engine(error=False) is None


def test_failed_task_cleanup_awaits_every_pending_worker():
    # Storage cleanup must not race outstanding tasks or mask the first failure.
    from foxes.engines.threads import ThreadsEngine

    events = []
    engine = ThreadsEngine(n_procs=2, verbosity=0)

    def await_task(task):
        events.append(task)
        if task == "bad":
            raise ValueError("secondary error")

    engine.await_result = await_task
    with pytest.warns(RuntimeWarning, match="secondary error"):
        engine._drain_failed_tasks({0: "bad", 1: "good"})
    assert events == ["bad", "good"]


def test_slurm_uses_common_lifecycle_without_starting_a_local_cluster(monkeypatch):
    # Verify scheduler selection with synthetic infrastructure, not a real queue.
    from foxes.engines import dask as module

    events = []

    class Context:
        dashboard_link = "synthetic dashboard"

        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *args):
            events.append("exit")

        def scale(self, **kwargs):
            events.append(kwargs)

        def job_script(self):
            return "synthetic job script"

    monkeypatch.setattr(module, "load_dask", lambda: None)
    monkeypatch.setattr(module, "load_distributed", lambda: None)
    monkeypatch.setattr(
        module,
        "_get_dask",
        lambda: SimpleNamespace(
            config=SimpleNamespace(set=lambda *args: Context()),
        ),
    )
    monkeypatch.setattr(
        module,
        "_get_distributed",
        lambda: SimpleNamespace(
            Client=lambda *args, **kwargs: Context(),
        ),
    )
    monkeypatch.setattr(
        module,
        "import_module",
        lambda *args, **kwargs: SimpleNamespace(
            SLURMCluster=lambda **kwargs: Context(),
        ),
    )
    with module.SlurmClusterEngine(cluster_pars={"nodes": 2}, verbosity=0):
        assert events == ["enter", {"jobs": 2}, "enter", "enter"]
    assert events[-3:] == ["exit", "exit", "exit"]


@pytest.mark.parametrize("encoding,ascii_bar", [("utf-8", False), ("ascii", True)])
def test_terminal_bar_adapts_to_stream_encoding(monkeypatch, encoding, ascii_bar):
    # Exercise tqdm's real encoding detection, not just the factory arguments.
    class Terminal(io.StringIO):
        @property
        def encoding(self):
            return encoding

        def isatty(self):
            return True

    monkeypatch.setattr("foxes.engines.progress._in_notebook", lambda: False)
    progress = CalculationProgress("test", 1, True, 1, stream=Terminal())
    try:
        assert progress.bar.ascii is ascii_bar
        progress.update()
        progress.finalizing()
    finally:
        progress.close()
