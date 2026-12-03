"""Unified output execution with constructor-defined, run-local scientific data."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.input.yaml.dict import run_outputs
from foxes.models.outputs import (
    FarmResultsOutput,
    FlowAnimation,
    FlowPlots2D,
    PointCalculator,
    PointResultsCountWriter,
    PointResultsOutput,
    RotorPointPlot,
    SliceData,
    SlicesData,
    StateTurbineMap,
    StatesRosePlotOutput,
    WindRoseBinPlot,
    _point_calculation,
)
from foxes.core import OutputList
from foxes.utils import Dict


@pytest.fixture
def algorithm():
    # Synthetic weighted states give exact state and mean reference fields.
    states = foxes.input.states.StatesTable(
        pd.DataFrame(
            {FV.WS: [6.0, 8.0, 10.0], FV.WEIGHT: [0.2, 0.3, 0.5]},
            index=[10, 20, 30],
        ),
        output_vars=[FV.WS, FV.WD, FV.TI, FV.RHO],
        fixed_vars={FV.WD: 270.0, FV.TI: 0.08, FV.RHO: 1.225},
    )
    farm = foxes.WindFarm()
    farm.add_turbine(
        foxes.Turbine([0.0, 0.0], H=90.0, D=100.0, turbine_models=["null_type"]),
        verbosity=0,
    )
    return foxes.algorithms.Downwind(
        farm, states, wake_models=[], rotor_model="centre", verbosity=0
    )


def _precomputed_slice_points():
    """Create reusable point fields on a six-point horizontal plane."""
    # Keep target coordinates rectangular and source fields state-resolved.
    points = np.array(
        [
            [-500.0, -500.0, 90.0],
            [-500.0, 0.0, 90.0],
            [-500.0, 500.0, 90.0],
            [500.0, -500.0, 90.0],
            [500.0, 0.0, 90.0],
            [500.0, 500.0, 90.0],
        ]
    )
    return xr.Dataset(
        {
            FV.WS: (
                (FC.STATE, FC.POINT),
                np.array([6.0, 8.0, 10.0])[:, None] + np.arange(6),
            ),
            FV.WD: ((FC.STATE, FC.POINT), np.full((3, 6), 270.0)),
            FV.WEIGHT: ((FC.STATE,), [0.2, 0.3, 0.5]),
        },
        coords={
            FC.STATE: [10, 20, 30],
            FC.POINT: np.arange(6),
            **{
                variable: ((FC.POINT,), points[:, i])
                for i, variable in enumerate((FV.X, FV.Y, FV.H))
            },
        },
    )


def _capture_slice_output_chunks(monkeypatch):
    """Record chunk-level array reuse before output finalization."""
    # Retain exact target, field and payload identities by engine chunk.
    captured = {
        "target_ids": {},
        "returned_keys": [],
        "payloads": {},
    }
    calculate = SliceData.calculate

    def capture_calculate(
        self, algo, mdata, fdata, tdata, model_results, chunk_results=None
    ):
        result = calculate(
            self, algo, mdata, fdata, tdata, model_results, chunk_results
        )
        assert "points" not in result[self._results_key][self.var("slice_metadata")]
        key = (mdata.chunki_states, mdata.chunki_points)
        captured["returned_keys"].append(set(result))
        captured["target_ids"].setdefault(key, set()).add(id(tdata))
        captured["payloads"].setdefault(key, {})[self.result_name] = result[
            self._results_key
        ]
        return result

    # Observe base implementations across SliceData subclasses.
    monkeypatch.setattr(SliceData, "calculate", capture_calculate)
    return captured


def _assert_slice_chunk_reuse(captured):
    """Check that each target chunk is copied once and borrowed by siblings."""
    # Every sibling must see the same source and common numerical field arrays.
    for key, outputs in captured["payloads"].items():
        assert len(captured["target_ids"][key]) == 1
        assert set(outputs) == {"slice_data", "flow_plot"}
        assert np.shares_memory(
            outputs["slice_data"]["values"][FV.WS],
            outputs["flow_plot"]["values"][FV.WS],
        )
        assert outputs["slice_data"]["points"] is outputs["flow_plot"]["points"]
        assert {FV.WS, FV.WD} <= outputs["slice_data"]["values"].keys() | outputs[
            "flow_plot"
        ]["values"].keys()


@pytest.mark.parametrize("variables", [[FV.REWS], None])
@pytest.mark.parametrize("states_sel", [None, [30, 10]])
@pytest.mark.parametrize("ret_dict", [False, True])
@pytest.mark.parametrize(
    "finalize,clear_mem", [(True, False), (False, False), (False, True)]
)
def test_outputs_calculate_missing_farm_results(
    algorithm, variables, states_sel, ret_dict, finalize, clear_mem
):
    output = FarmResultsOutput(
        variables=variables,
        add_turbine_names=False,
        add_farm_names=False,
        add_cluster_names=False,
    )
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        returned = algorithm.calc_outputs(
            outputs=output,
            states_sel=states_sel,
            ret_dict=ret_dict,
            finalize=finalize,
            clear_mem=clear_mem,
        )
    if ret_dict:
        assert set(returned) == {FC.FARM_RESULTS}
        returned = returned[FC.FARM_RESULTS]
    assert isinstance(returned, xr.Dataset)
    if variables is None:
        assert {FV.REWS, FV.WD, FV.D} <= set(returned.data_vars)
    else:
        assert set(returned.data_vars) == {FV.REWS}
    np.testing.assert_array_equal(
        returned[FC.STATE], [10, 20, 30] if states_sel is None else states_sel
    )
    np.testing.assert_allclose(
        returned[FV.REWS].values[:, 0],
        [6.0, 8.0, 10.0] if states_sel is None else [10.0, 6.0],
    )
    assert algorithm.initialized == (not finalize and not clear_mem)
    assert not algorithm.running
    if algorithm.initialized:
        algorithm.finalize()


@pytest.mark.parametrize("ret_dict", [False, True])
def test_farm_output_plot_survives_delegation(algorithm, ret_dict):
    figure, axes = plt.subplots()
    try:
        output = StateTurbineMap(
            variable=FV.REWS, result_name="speed", plot_pars={"ax": axes}
        )
        with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
            returned = algorithm.calc_outputs(outputs=output, ret_dict=ret_dict)
        if ret_dict:
            assert set(returned) == {"speed"}
            returned = returned["speed"]
        assert returned is axes
        np.testing.assert_allclose(
            np.asarray(axes.collections[0].get_array()).ravel(), [6.0, 8.0, 10.0]
        )
    finally:
        plt.close(figure)


@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
@pytest.mark.parametrize("entry", ["calc_farm", "calc_outputs", "calc_points"])
def test_slice_execution_contract(algorithm, plane, entry, monkeypatch):
    output = SliceData(
        plane=plane, variables=[FV.WS], grid_pars={"n_img_points": (2, 3)}
    )
    blocks = []
    original = _point_calculation.point_blocks

    def bounded_blocks(*args, **kwargs):
        for targets in original(*args, **kwargs):
            blocks.append(targets.n_targets)
            yield targets

    monkeypatch.setattr(_point_calculation, "point_blocks", bounded_blocks)
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        if entry == "calc_farm":
            result = algorithm.calc_farm(outputs=output)
            assert blocks == [2, 2, 2] * 2
        else:
            farm = algorithm.calc_farm(outputs="farm_results_all", finalize=False)
            if entry == "calc_outputs":
                result = algorithm.calc_outputs(outputs=output, farm_results=farm)
            else:
                algorithm.init_model(output)
                points = output.get_calc_points(algorithm).copy()[::-1]

                def forbidden_points(_):
                    raise AssertionError("calc_points must ignore output grids")

                monkeypatch.setattr(output, "get_calc_points", forbidden_points)
                result = algorithm.calc_points(farm, points=points, outputs=output)
            assert not blocks
    assert result[FV.WS].dims == (FC.STATE, plane[1], plane[0])
    np.testing.assert_array_equal(result[FC.STATE], [10, 20, 30])
    np.testing.assert_allclose(result[FV.WS].values[:, 0, 0], [6.0, 8.0, 10.0])
    assert result.sizes[plane[0]] == 2
    assert result.sizes[plane[1]] == 3


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("reduction", ["states", "mean"])
def test_slice_outputs_reuse_target_arrays(algorithm, monkeypatch, reverse, reduction):
    # Configure overlapping outputs with independently filtered final datasets.
    slice_output = SliceData(
        variables=[FV.WS, FV.WD],
        reduction=reduction,
        states_sel=[30, 10],
        grid_pars={"n_img_points": (2, 3)},
        result_name="slice_data",
    )
    flow_output = FlowPlots2D(
        var=FV.WS,
        reduction=reduction,
        states_sel=[10, 30],
        plot=False,
        grid_pars={"n_img_points": (2, 3)},
        result_name="flow_plot",
    )
    outputs = [flow_output, slice_output] if reverse else [slice_output, flow_output]

    # Supply the exact same target dataset to both output collectors.
    precomputed = _precomputed_slice_points()
    captured = _capture_slice_output_chunks(monkeypatch)

    # Run output-only chunking with precomputed target fields.
    def reject_calc_points(_algo):
        raise AssertionError("Supplied point data must be reused")

    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        farm = algorithm.calc_farm(outputs="farm_results_all", finalize=False)
        for output in outputs:
            monkeypatch.setattr(output, "get_calc_points", reject_calc_points)
        results = algorithm.calc_outputs(
            outputs=outputs,
            farm_results=farm,
            point_results=precomputed,
            ret_dict=True,
        )

    # Verify both shared numerical storage and independent public filtering.
    assert set(results) == {"slice_data", "flow_plot"}
    _assert_slice_chunk_reuse(captured)
    assert FV.WD in results["slice_data"]
    flow_data = results["flow_plot"][1]
    assert FV.WD not in flow_data
    if reduction == "states":
        np.testing.assert_array_equal(results["slice_data"][FC.STATE], [30, 10])
        np.testing.assert_array_equal(results["flow_plot"][2], [10, 30])
        flow_speed = flow_data[FV.WS].sel({FC.STATE: [30, 10]})
    else:
        flow_speed = flow_data[FV.WS]
    xr.testing.assert_equal(results["slice_data"][FV.WS], flow_speed)


@pytest.mark.parametrize("engine", ["numpy", "process"])
def test_mean_flow_plot_on_precomputed_points(algorithm, engine):
    # Exercise the shared target payload through the selected engine.
    output = FlowPlots2D(
        var=FV.WS,
        reduction="mean",
        plot=True,
        ret_data=True,
        grid_pars={"n_img_points": (2, 3)},
    )
    with foxes.Engine.new(
        engine, n_procs=2, chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        farm = algorithm.calc_farm(outputs="farm_results_all", finalize=False)
        figure, data = algorithm.calc_outputs(
            outputs=output, farm_results=farm, point_results=_precomputed_slice_points()
        )

    # Rendering and the numerical weighted mean must both survive transport.
    try:
        np.testing.assert_allclose(
            data[FV.WS].values, np.array([[8.6, 11.6], [9.6, 12.6], [10.6, 13.6]])
        )
    finally:
        plt.close(figure)


@pytest.mark.parametrize("farm_variables", [None, [], [FV.P], [FV.AMB_WD]])
@pytest.mark.parametrize("states_sel", [None, [30, 10], [30, 10, 20]])
@pytest.mark.parametrize("dynamic_points", [False, True])
def test_requested_points_keep_scientific_farm_inputs(
    algorithm, monkeypatch, farm_variables, states_sel, dynamic_points
):
    points = np.array([[1200.0, 0.0, 90.0]])
    if dynamic_points:
        points = np.array(
            [[[800.0, 0.0, 90.0]], [[1000.0, 0.0, 90.0]], [[1200.0, 0.0, 90.0]]]
        )

    class RequestedPoints(FarmResultsOutput):
        def get_calc_points(self, algo):
            return points

    algorithm.farm.turbines[0].models = ["NREL5MW"]
    algo = foxes.algorithms.Downwind(
        algorithm.farm,
        algorithm.states,
        rotor_model="centre",
        wake_models=["Jensen_linear_k007"],
        verbosity=0,
    )
    output = RequestedPoints(variables=farm_variables)
    default_fields = algo.mbook.outputs["farm_results_default"].fdata_variables.copy()
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=1, verbosity=0
    ):
        farm = algo.calc_farm(outputs="farm_results_all", finalize=False)
        expected = algo.calc_points(
            farm, points=points, outputs=PointResultsOutput(variables=[FV.WS])
        )
        farm_states = []
        farm_selections = []
        original_calc_farm = algo.calc_farm

        def calc_farm(*args, **kwargs):
            farm_selections.append(kwargs["outputs"].fdata_variables)
            returned = original_calc_farm(*args, **kwargs)
            farm_states.extend(returned[FC.STATE].values)
            return returned

        monkeypatch.setattr(algo, "calc_farm", calc_farm)
        result = algo.calc_outputs(
            outputs=[
                output,
                PointResultsOutput(variables=[FV.WS]),
            ],
            states_sel=states_sel,
        )
    if states_sel is not None:
        expected = expected.sel({FC.STATE: states_sel})
        farm = farm.sel({FC.STATE: states_sel})
    np.testing.assert_array_equal(farm_states, farm[FC.STATE])
    if farm_variables is None:
        assert farm_selections == [None]
    else:
        assert len(farm_selections) == 1
        assert farm_selections[0] == list(
            dict.fromkeys(default_fields + farm_variables)
        )
        for variable in farm_variables:
            xr.testing.assert_allclose(
                result[FC.FARM_RESULTS][variable], farm[variable]
            )
    assert output.fdata_variables == farm_variables
    assert algo.mbook.outputs["farm_results_default"].fdata_variables == default_fields
    xr.testing.assert_allclose(result[FC.POINT_RESULTS], expected)
    if farm_variables is None or FV.P in farm_variables:
        xr.testing.assert_allclose(result[FC.FARM_RESULTS][FV.P], farm[FV.P])
    else:
        assert FV.P not in result[FC.FARM_RESULTS]
    np.testing.assert_array_less(
        result[FC.POINT_RESULTS][FV.WS].values[:, 0], farm[FV.AMB_REWS].values[:, 0]
    )


@pytest.mark.parametrize("with_farm", [False, True])
def test_precomputed_points_skip_science_and_requested_grids(
    algorithm, monkeypatch, with_farm
):
    output = SliceData(
        variables=[FV.WS], reduction="mean", grid_pars={"n_img_points": (2, 3)}
    )
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        farm = algorithm.calc_farm(outputs="farm_results_all", finalize=False)
        algorithm.init_model(output)
        points = output.get_calc_points(algorithm)
        results = algorithm.calc_points(
            farm, points=points, outputs=PointResultsOutput(), finalize=False
        )
        results[FV.WS] = xr.full_like(results[FV.WS], 17.0)

        def forbidden(*args, **kwargs):
            raise AssertionError("Precomputed point results must not be recalculated")

        monkeypatch.setattr(output, "get_calc_points", forbidden)
        monkeypatch.setattr(algorithm.states, "calculate", forbidden)
        returned = algorithm.calc_outputs(
            outputs=output,
            farm_results=farm if with_farm else None,
            point_results=results,
        )
    np.testing.assert_allclose(returned[FV.WS], 17.0)


@pytest.mark.parametrize("farm_variables", [None, [], [FV.REWS]])
@pytest.mark.parametrize("states_sel", [None, [30, 10]])
def test_precomputed_points_calculate_only_explicit_farm_fields(
    algorithm, monkeypatch, farm_variables, states_sel
):
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=1, verbosity=0
    ):
        points = algorithm.calc_points(
            None,
            points=np.array([[1200.0, 0.0, 90.0]]),
            ambient=True,
            outputs=PointResultsOutput(variables=[FV.WS]),
            finalize=False,
        )
        points[FV.WS] = xr.full_like(points[FV.WS], 17.0)
        farm_selections = []
        original_calc_farm = algorithm.calc_farm

        def calc_farm(*args, **kwargs):
            farm_selections.append(kwargs["outputs"].fdata_variables)
            return original_calc_farm(*args, **kwargs)

        def forbidden(*args, **kwargs):
            pytest.fail("Precomputed points must not trigger farm science")

        monkeypatch.setattr(algorithm, "calc_farm", calc_farm)
        if not farm_variables:
            monkeypatch.setattr(algorithm.states, "calculate", forbidden)
        result = algorithm.calc_outputs(
            outputs=[
                FarmResultsOutput(variables=farm_variables),
                PointResultsOutput(variables=[FV.WS]),
            ],
            point_results=points,
            states_sel=states_sel,
        )
    if states_sel is not None:
        points = points.sel({FC.STATE: states_sel})
    xr.testing.assert_identical(result[FC.POINT_RESULTS], points)
    if farm_variables:
        assert farm_selections == [farm_variables]
        np.testing.assert_allclose(
            result[FC.FARM_RESULTS][FV.REWS].values[:, 0],
            [6.0, 8.0, 10.0] if states_sel is None else [10.0, 6.0],
        )
        np.testing.assert_array_equal(
            result[FC.FARM_RESULTS][FC.STATE], points[FC.STATE]
        )
    else:
        assert farm_selections == []
        assert FV.REWS not in result[FC.FARM_RESULTS]


@pytest.mark.parametrize("with_farm", [False, True])
@pytest.mark.parametrize("collector", [False, True])
def test_empty_farm_requirements_ignore_supplied_results(
    algorithm, monkeypatch, with_farm, collector
):
    output = (
        FarmResultsOutput(variables=[]) if collector else RotorPointPlot(plot=False)
    )
    farm = (
        xr.Dataset(
            {FV.P: ((FC.STATE, FC.TURBINE), [[123.0]])},
            coords={FC.STATE: [999], FC.TURBINE: [999]},
        )
        if with_farm
        else None
    )
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0) as engine:

        def forbidden(*args, **kwargs):
            pytest.fail("Metadata-only outputs must not dispatch worker chunks")

        monkeypatch.setattr(engine, "_run_calculation", forbidden)
        returned = algorithm.calc_outputs(
            outputs=output, farm_results=farm, states_sel=[30, 10]
        )
    assert isinstance(returned, xr.Dataset)
    if collector:
        xr.testing.assert_identical(returned, xr.Dataset())
    else:
        np.testing.assert_allclose(returned["weights"].sum(), 1.0)


def test_precomputed_points_ignore_unused_farm_results(algorithm):
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        points = algorithm.calc_points(
            None,
            points=np.array([[1200.0, 0.0, 90.0]]),
            ambient=True,
            outputs=PointResultsOutput(variables=[FV.WS]),
        )
        unrelated_farm = xr.Dataset(
            {FV.P: ((FC.STATE, FC.TURBINE), [[123.0]])},
            coords={FC.STATE: [999], FC.TURBINE: [999]},
        )
        returned = algorithm.calc_outputs(
            outputs=PointResultsOutput(variables=[FV.WS]),
            point_results=points,
            farm_results=unrelated_farm,
            states_sel=[30, 10],
        )
    xr.testing.assert_identical(returned, points.sel({FC.STATE: [30, 10]}))


@pytest.mark.parametrize("entry", ["calc_farm", "calc_outputs"])
def test_outputs_reuse_first_grid(algorithm, entry, monkeypatch):
    # Generated sources run once; supplied engine targets need no private science.
    calls = []
    point_blocks = _point_calculation.point_blocks

    def capture(*args, **kwargs):
        calls.append(args[3])
        return point_blocks(*args, **kwargs)

    monkeypatch.setattr(_point_calculation, "point_blocks", capture)
    outputs = [
        SliceData(grid_pars={"n_img_points": (2, 3)}, result_name="first"),
        SliceData(grid_pars={"n_img_points": (3, 2)}, result_name="second"),
    ]

    def forbidden(*args, **kwargs):
        raise AssertionError("Only the first output may build a grid")

    monkeypatch.setattr(outputs[1], "get_calc_points", forbidden)
    with foxes.Engine.new("numpy", verbosity=0):
        results = getattr(algorithm, entry)(outputs=outputs)
    xr.testing.assert_identical(results["first"], results["second"])
    assert len(calls) == (1 if entry == "calc_farm" else 0)


@pytest.mark.parametrize("backend", ["numpy", "process"])
def test_farm_collector_can_precede_a_nested_point_source(algorithm, backend):
    points = np.array([[10.0, 0.0, 90.0], [20.0, 0.0, 90.0]])
    source = PointCalculator(points=points, result_name="source")
    collector = PointResultsOutput(variables=[FV.WS])
    with foxes.Engine.new(
        backend, n_procs=3, chunk_size_states=2, chunk_size_points=1, verbosity=0
    ):
        result = algorithm.calc_farm(
            outputs=[collector, foxes.core.OutputList(outputs=[source])]
        )
    np.testing.assert_array_equal(result["source"].x, points[:, 0])
    assert result[FC.POINT_RESULTS][FV.WS].dims == (FC.STATE, FC.POINT)
    np.testing.assert_array_equal(
        result[FC.POINT_RESULTS][FV.WS], [[6, 6], [8, 8], [10, 10]]
    )


@pytest.mark.parametrize(
    "farm_states, states_sel",
    [([30, 10], None), ([30, 10, 20], None), ([30, 10, 20], [20, 10])],
)
def test_configured_dynamic_points_follow_reused_farm_states(
    algorithm, farm_states, states_sel
):
    states = np.array([10, 20, 30])
    points = np.zeros((len(states), 2, 3))
    points[:, :, 0] = 10.0 * states[:, None] + [0.0, 5.0]
    points[:, :, 2] = 90.0
    with foxes.Engine.new(
        "numpy", chunk_size_states=1, chunk_size_points=1, verbosity=0
    ):
        farm = algorithm.calc_farm(outputs="farm_results_all").sel(
            {FC.STATE: farm_states}
        )
        result = algorithm.calc_outputs(
            outputs=PointCalculator(points=points),
            farm_results=farm,
            states_sel=states_sel,
        )

    expected_states = farm_states if states_sel is None else states_sel
    positions = np.searchsorted(states, expected_states)
    np.testing.assert_array_equal(result[FC.STATE], expected_states)
    np.testing.assert_array_equal(result.x, points[positions, :, 0])
    expected_speed = np.array([6.0, 8.0, 10.0])[positions]
    np.testing.assert_allclose(result[FV.WS], np.column_stack([expected_speed] * 2))


@pytest.mark.parametrize(
    "entry", ["calc_farm", "calc_points", "calc_outputs", "precomputed"]
)
def test_binned_rose_selects_a_point_from_the_matching_tile(algorithm, entry):
    points = np.array([[0.0, 0.0, 90.0], [500.0, 0.0, 90.0]])
    rose = WindRoseBinPlot(
        FV.TI,
        [0.0, 9.0, 20.0],
        point=1,
        use_points=True,
        ws_var=FV.WS,
        plot=False,
    )
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=1, verbosity=0
    ):
        if entry == "calc_points":
            result = algorithm.calc_points(None, points, outputs=rose, ambient=True)
        elif entry == "precomputed":
            data = algorithm.calc_points(
                None, points, outputs="point_results_all", ambient=True, finalize=False
            )
            data[FV.TI] = xr.full_like(data[FV.TI], 0.08)
            data[FV.TI].loc[{FC.POINT: 1}] = 0.15
            data = data.assign_coords({FC.POINT: ["near", "far"]})
            result = algorithm.calc_outputs(outputs=rose, point_results=data)
        else:
            source = PointCalculator(points=points)
            result = getattr(algorithm, entry)(outputs=[source, rose])[rose.result_name]
    expected = 0.15 if entry == "precomputed" else 0.08
    np.testing.assert_allclose(result[FV.TI].sel({FV.AMB_WD: 270}), [expected] * 2)


@pytest.mark.parametrize("dynamic", [False, True])
def test_precomputed_geometry_broadcasts_only_static_coordinates(algorithm, dynamic):
    results = _precomputed_slice_points()
    x = np.broadcast_to(
        results[FV.X], (results.sizes[FC.STATE], results.sizes[FC.POINT])
    )
    x = x.copy()
    if dynamic:
        x[1] += 10.0
    results = results.assign_coords({FV.X: ((FC.STATE, FC.POINT), x)})
    algorithm.initialize()
    coordinates = algorithm._prepare_point_results(results)[FC.TARGETS].to_numpy()
    np.testing.assert_array_equal(coordinates[:, :, 0, 0], x)
    assert (coordinates.strides[0] == 0) == (not dynamic)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("states_sel", [None, [10, 30]])
def test_precomputed_point_state_order_and_subset(algorithm, packed, states_sel):
    results = _precomputed_slice_points().sel({FC.STATE: [30, 10]})
    results = results.assign_coords({FC.POINT: [11, 12, 21, 22, 31, 32]})
    if packed:
        geometry = np.stack([results[v] for v in (FV.X, FV.Y, FV.H)], axis=-1)
        results = results.drop_vars([FV.X, FV.Y, FV.H]).assign(
            {FC.TARGETS: ((FC.POINT, FC.XYH), geometry)}
        )
    expected = results if states_sel is None else results.sel({FC.STATE: states_sel})
    outputs = OutputList(
        outputs=[PointResultsOutput(variables=[FV.WS, FV.WEIGHT])],
        result_name_map={FC.POINT_RESULTS: "renamed"},
    )
    with foxes.Engine.new(
        "numpy", chunk_size_states=1, chunk_size_points=2, verbosity=0
    ):
        actual = algorithm.calc_outputs(
            outputs=outputs, point_results=results, states_sel=states_sel, ret_dict=True
        )["renamed"]
    assert actual[FV.WS].dims == (FC.STATE, FC.POINT)
    np.testing.assert_array_equal(actual[FC.STATE], expected[FC.STATE])
    np.testing.assert_array_equal(actual[FC.POINT], expected[FC.POINT])
    np.testing.assert_allclose(actual[FV.WS], expected[FV.WS])
    np.testing.assert_allclose(actual[FV.WEIGHT][:, 0], expected[FV.WEIGHT])
    np.testing.assert_allclose(actual[FV.H], 90.0)


@pytest.mark.parametrize("reverse", [False, True])
def test_mean_calculator_preserves_farm_weights_in_output_chain(algorithm, reverse):
    points = _precomputed_slice_points()
    farm = xr.Dataset(
        {FV.WEIGHT: ((FC.STATE, FC.TURBINE), [[0.6], [0.3], [0.1]])},
        coords={FC.STATE: [10, 20, 30], FC.TURBINE: [0]},
    )
    outputs = [
        PointCalculator(states_mean=True, variables=[FV.WS], result_name="calculator"),
        PointResultsOutput(aggregate_states=True, variables=[FV.WS]),
        SliceData(
            aggregate_states=True,
            states_sel=[10, 20],
            variables=[FV.WS],
            result_name="selected",
        ),
    ]
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=3, verbosity=0
    ):
        actual = algorithm.calc_outputs(
            outputs=outputs[::-1] if reverse else outputs,
            farm_results=farm,
            point_results=points,
        )
    np.testing.assert_allclose(actual["calculator"][FV.WS], 7.0 + np.arange(6))
    np.testing.assert_allclose(actual[FC.MEAN_POINT_RESULTS][FV.WS], 8.6 + np.arange(6))
    np.testing.assert_allclose(
        np.sort(actual["selected"][FV.WS].values.ravel()), 7.2 + np.arange(6)
    )


@pytest.mark.parametrize("mean", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_chunk_limited_slice_with_independent_collector_fields(
    algorithm, mean, reverse
):
    points = _precomputed_slice_points()
    outputs = [
        PointResultsOutput(aggregate_states=mean, variables=[FV.WS]),
        SliceData(
            aggregate_states=mean, variables=[FV.WD], chunk=0, result_name="slice"
        ),
    ]
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=3, verbosity=0
    ):
        actual = algorithm.calc_outputs(
            outputs=outputs[::-1] if reverse else outputs, point_results=points
        )
    key = FC.MEAN_POINT_RESULTS if mean else FC.POINT_RESULTS
    expected = 8.6 + np.arange(6) if mean else points[FV.WS]
    np.testing.assert_allclose(actual[key][FV.WS], expected)
    np.testing.assert_allclose(actual["slice"][FV.WD], 270.0)


def test_mean_interval_writer_with_chunk_limited_slice(algorithm, tmp_path):
    points = _precomputed_slice_points()
    writer = PointResultsCountWriter(
        "points", 2, variables=[FV.WS], aggregate_states=True, out_dir=tmp_path
    )
    slicer = SliceData(
        aggregate_states=True, variables=[FV.WD], chunk=(0, 0), result_name="slice"
    )
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=3, verbosity=0
    ):
        actual = algorithm.calc_outputs(outputs=[writer, slicer], point_results=points)
    np.testing.assert_allclose(actual["slice"][FV.WD], 270.0)
    with xr.open_dataset(tmp_path / "points_000000.nc") as written:
        assert set(written.data_vars) == {FV.WS}
        np.testing.assert_allclose(written[FV.WS][:, 0], 7.2 + np.arange(6))
    with xr.open_dataset(tmp_path / "points_000001.nc") as written:
        np.testing.assert_allclose(written[FV.WS][:, 0], 10.0 + np.arange(6))


@pytest.mark.parametrize("mode", ["raw", "mean", "slice"])
@pytest.mark.parametrize("reverse", [False, True])
def test_chunk_limited_ambient_sibling_does_not_change_full_output(
    algorithm, mode, reverse
):
    points = _precomputed_slice_points()
    points[FV.AMB_WS] = points[FV.WS] + 1
    full = (
        SliceData(variables=[FV.WS], aggregate_states=True, result_name="full")
        if mode == "slice"
        else PointResultsOutput(ambient_vars=False, aggregate_states=mode == "mean")
    )
    preview = SliceData(
        variables=[FV.AMB_WS],
        aggregate_states=mode != "raw",
        chunk=0,
        result_name="preview",
    )
    key = {"raw": FC.POINT_RESULTS, "mean": FC.MEAN_POINT_RESULTS, "slice": "full"}[
        mode
    ]
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=3, verbosity=0
    ):
        expected = algorithm.calc_outputs(outputs=full, point_results=points)
        actual = algorithm.calc_outputs(
            outputs=[preview, full] if reverse else [full, preview],
            point_results=points,
        )
    xr.testing.assert_identical(actual[key], expected)
    assert FV.AMB_WS in actual["preview"]


@pytest.mark.parametrize("extra_point", [False, True])
def test_multiple_planes_use_supplied_geometry(algorithm, extra_point):
    lower = _precomputed_slice_points()
    upper = lower.assign_coords({FV.H: lower[FV.H] + 20}).assign(
        {FV.WS: lower[FV.WS] + 100}
    )
    data = xr.concat([lower, upper], dim=FC.POINT, data_vars="minimal")
    order = np.column_stack((np.arange(6), np.arange(6, 12))).ravel()
    if extra_point:
        order = np.append(order, 0)
    data = data.isel({FC.POINT: order}).assign_coords({FC.POINT: np.arange(len(order))})
    output = SlicesData(positions=[110.0, 90.0])
    with foxes.Engine.new("numpy", chunk_size_points=2, verbosity=0):
        if extra_point:
            with pytest.raises(ValueError, match="rectangular"):
                algorithm.calc_outputs(outputs=output, point_results=data)
            return
        result = algorithm.calc_outputs(outputs=output, point_results=data)
    np.testing.assert_array_equal(result["z"], [110, 90])
    np.testing.assert_allclose(result[FV.WS].isel(state=0, x=0, y=0), [106, 6])


@pytest.mark.parametrize("reverse", [False, True])
def test_mean_slices_share_fields_with_partial_selection(
    algorithm, reverse, monkeypatch
):
    # A later partial selection must preserve earlier slice metadata and fields.
    outputs = [
        SliceData(
            variables=[FV.WS],
            reduction="mean",
            result_name="all_states",
            grid_pars={"n_img_points": (2, 3)},
        ),
        SliceData(
            variables=[FV.WD],
            reduction="mean",
            states_isel=[0, 2],
            result_name="selected",
            grid_pars={"n_img_points": (2, 3)},
        ),
    ]
    captured = _capture_slice_output_chunks(monkeypatch)
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        results = algorithm.calc_farm(outputs=outputs[::-1] if reverse else outputs)
    np.testing.assert_allclose(results["all_states"][FV.WS], 8.6)
    np.testing.assert_allclose(results["selected"][FV.WD], 189.0)
    assert all(keys == {FC.MEAN_POINT_RESULTS} for keys in captured["returned_keys"])


@pytest.mark.parametrize("reverse", [False, True])
def test_mean_slice_ignores_zero_weight_nans_with_partial_sibling(algorithm, reverse):
    points = _precomputed_slice_points()
    points[FV.WEIGHT].values[:] = [0.0, 0.25, 0.75]
    points[FV.WS].values[0] = np.nan
    points[FV.WD].values[0] = np.nan
    all_states = SliceData(
        variables=[FV.WS, FV.WD], reduction="mean", result_name="all"
    )
    subset = SliceData(reduction="mean", states_isel=[1], result_name="subset")
    outputs = [subset, all_states] if reverse else [all_states, subset]
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        expected = algorithm.calc_outputs(outputs=all_states, point_results=points)
        actual = algorithm.calc_outputs(outputs=outputs, point_results=points)
    xr.testing.assert_identical(actual["all"], expected)
    np.testing.assert_allclose(
        np.sort(actual["all"][FV.WS].values, axis=None), 9.5 + np.arange(6)
    )
    np.testing.assert_allclose(actual["all"][FV.WD], 270.0)


def test_output_selectors_remain_strings_and_lists(algorithm):
    algorithm.mbook.outputs["mean_speed"] = SliceData(
        variables=[FV.WS],
        reduction="mean",
        grid_pars={"n_img_points": (2, 3)},
        result_name="mean_speed",
    )
    with foxes.Engine.new("numpy", verbosity=0):
        result = algorithm.calc_farm(outputs=["farm_results_all", "mean_speed"])
    assert set(result) == {FC.FARM_RESULTS, "mean_speed"}
    np.testing.assert_allclose(result["mean_speed"][FV.WS], 8.6)


@pytest.mark.parametrize("algorithm_type", ["Downwind", "Iterative"])
@pytest.mark.parametrize("selector", ["name", "list", "instance", "chain"])
@pytest.mark.parametrize("ret_dict", [False, True])
def test_farm_result_mapping_is_opt_in(algorithm, algorithm_type, selector, ret_dict):
    # Keep ordinary returns unchanged and preserve the actual grouped key on request.
    algorithm.farm.turbines[0].models = ["NREL5MW"]
    algo = getattr(foxes.algorithms, algorithm_type)(
        algorithm.farm, algorithm.states, wake_models=[], verbosity=0
    )
    output = algo.mbook.outputs["total_results_mean"]
    outputs = {
        "name": "total_results_mean",
        "list": ["total_results_mean"],
        "instance": output,
        "chain": foxes.core.OutputList(outputs=[output]),
    }[selector]
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        returned = algo.calc_farm(outputs=outputs, ret_dict=ret_dict)
    if ret_dict:
        assert set(returned) == {FC.MEAN_TOTAL_FARM_RESULTS}
        returned = returned[FC.MEAN_TOTAL_FARM_RESULTS]
    assert isinstance(returned, xr.Dataset)
    np.testing.assert_allclose(returned[FV.REWS], 8.6)


@pytest.mark.parametrize("entry", ["calc_points", "calc_outputs"])
@pytest.mark.parametrize("precomputed", [False, True])
@pytest.mark.parametrize("ret_dict", [False, True])
def test_point_result_mapping_survives_delegation(
    algorithm, entry, precomputed, ret_dict
):
    # Exercise both calc_outputs delegation branches and direct point execution.
    output = SliceData(
        variables=[FV.WS], result_name="speed", grid_pars={"n_img_points": (2, 3)}
    )
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        algorithm.initialize()
        algorithm.init_model(output)
        points = output.get_calc_points(algorithm).copy()
        options = {"outputs": output, "ret_dict": ret_dict, "ambient": True}
        if precomputed:
            data = algorithm.calc_points(None, points=points, ambient=True)
            data[FV.WS] = xr.full_like(data[FV.WS], 17.0)
            options["point_results"] = data
        elif entry == "calc_points":
            options["points"] = points
        returned = getattr(algorithm, entry)(farm_results=None, **options)
    if ret_dict:
        assert set(returned) == {"speed"}
        returned = returned["speed"]
    np.testing.assert_allclose(
        returned[FV.WS].values[:, 0, 0],
        [17.0] * 3 if precomputed else [6.0, 8.0, 10.0],
    )


@pytest.mark.parametrize("outputs", [None, []])
@pytest.mark.parametrize("entry", ["calc_farm", "calc_points", "calc_outputs"])
def test_keyed_disabled_collection_stays_empty(algorithm, entry, outputs):
    # Key preservation never fabricates a result when collection is disabled.
    options = {"outputs": outputs, "ret_dict": True}
    if entry == "calc_points":
        options.update(farm_results=None, points=np.zeros((1, 3)), ambient=True)
    with foxes.Engine.new("numpy", verbosity=0):
        assert getattr(algorithm, entry)(**options) == {}


def test_keyed_output_errors_remain_explicit(algorithm):
    with foxes.Engine.new("numpy", verbosity=0):
        with pytest.raises(KeyError, match="missing_output"):
            algorithm.calc_farm(outputs="missing_output", ret_dict=True)


def test_output_only_farm_mapping_and_iterative_solver_history(algorithm):
    # Output-only collection and optional solver history have independent shapes.
    algorithm.farm.turbines[0].models = ["NREL5MW"]
    algo = foxes.algorithms.Iterative(
        algorithm.farm, algorithm.states, wake_models=[], verbosity=0
    )
    with foxes.Engine.new("numpy", verbosity=0):
        results, downwind = algo.calc_farm(ret_dict=True, ret_dwnd_order=True)
        returned = algo.calc_outputs(
            farm_results=results[FC.FARM_RESULTS],
            outputs="farm_results",
            ret_dict=True,
        )
    assert set(results) == set(returned) == {FC.FARM_RESULTS}
    xr.testing.assert_identical(returned[FC.FARM_RESULTS], results[FC.FARM_RESULTS])
    assert isinstance(downwind, xr.Dataset)


def test_multiple_planes_write_once(algorithm, tmp_path, monkeypatch):
    output = SlicesData(
        positions=[80.0, 100.0],
        variables=[FV.WS],
        grid_pars={"n_img_points": (2, 3)},
        to_file="planes.nc",
        out_dir=tmp_path,
    )
    writes = []
    original = output._write_data

    def write(data, verbosity, write_pars):
        writes.append(dict(data.sizes))
        assert verbosity == algorithm.verbosity
        original(data, verbosity, write_pars)

    monkeypatch.setattr(output, "_write_data", write)
    with foxes.Engine.new("numpy", chunk_size_points=2, verbosity=0):
        result = algorithm.calc_farm(outputs=output)
    assert len(writes) == 1
    np.testing.assert_array_equal(result["z"], [80.0, 100.0])
    with xr.open_dataset(tmp_path / "planes.nc") as written:
        xr.testing.assert_allclose(written, result)


def test_state_rose_without_farm_results(algorithm):
    output = StatesRosePlotOutput(point=(0.0, 0.0, 90.0), plot=False)
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=1, verbosity=0
    ):
        result = algorithm.calc_outputs(outputs=output)
    assert float(result["frequency"].sum()) == pytest.approx(100.0)


def test_configured_yaml_output(algorithm):
    configuration = Dict(
        outputs=[
            Dict(
                output_type="SliceData",
                plane="xz",
                variables=[FV.WS],
                reduction="mean",
                grid_pars={"n_img_points": (2, 3)},
                result_labels="$slice",
            )
        ]
    )
    with foxes.Engine.new("numpy", chunk_size_points=2, verbosity=0):
        farm = algorithm.calc_farm(outputs="farm_results_all", finalize=False)
        outputs, storage = run_outputs(
            configuration,
            algorithm,
            farm_results=farm,
            with_engine=True,
            ret_results_storage=True,
            verbosity=0,
        )
    assert storage["$slice"] is outputs[0][1][0]
    np.testing.assert_allclose(storage["$slice"][FV.WS], 8.6)


def test_promoted_outputs_have_no_dataset_bound_aliases():
    names = (
        "FarmLayoutOutput",
        "FlowPlots2D",
        "SliceData",
        "SlicesData",
        "RosePlotOutput",
        "StatesRosePlotOutput",
        "WindRoseBinPlot",
    )
    for name in names:
        assert issubclass(getattr(foxes.models.outputs, name), foxes.core.Output)
        assert not hasattr(foxes, "output")
    output = FlowPlots2D(plane="yz", grid_pars={"n_img_points": (2, 3)})
    assert not any(
        isinstance(value, (np.ndarray, xr.Dataset)) for value in vars(output).values()
    )


def test_slice_and_flow_outputs_do_not_inherit_animation_behavior():
    assert issubclass(FlowAnimation, SliceData)
    assert issubclass(FlowPlots2D, SliceData)
    assert not issubclass(SliceData, FlowAnimation)
    assert not issubclass(FlowPlots2D, FlowAnimation)
    for output in (SliceData(), SlicesData([90.0]), FlowPlots2D(plot=False)):
        for attribute in ("base_name", "fps", "figsize", "plot_pars", "layout_pars"):
            assert not hasattr(output, attribute)
        assert not hasattr(output, "_render")


@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
@pytest.mark.parametrize("reduction", ["states", "mean"])
@pytest.mark.parametrize("plot", [False, True])
def test_named_flow_plot_uses_slice_data(
    algorithm, monkeypatch, capsys, plane, reduction, plot
):
    name = f"flow_plot_{plane}_{reduction}"
    output = algorithm.mbook.outputs[name]
    output.grid_pars = {"n_img_points": (2, 3)}
    output.plot = plot
    output.ret_data = True
    algorithm.verbosity = 2

    def forbidden(*args, **kwargs):
        raise AssertionError("Static flow plots must not initialize animation behavior")

    monkeypatch.setattr(FlowAnimation, "initialize", forbidden)
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        result = algorithm.calc_farm(outputs=name)
    printed = capsys.readouterr().out
    assert output._results_key == (
        FC.MEAN_POINT_RESULTS if reduction == "mean" else FC.POINT_RESULTS
    )
    assert output._selection_key == output.var("slice_selection")
    assert f"  {FC.POINTS}: ndarray" in printed
    assert "animation" not in printed.lower()
    if plot:
        import matplotlib.pyplot as plt

        figures, data = result
        figures = [figures] if reduction == "mean" else figures
        try:
            assert len(figures) == (1 if reduction == "mean" else 3)
            for figure in figures:
                figure.canvas.draw()
        finally:
            for figure in figures:
                plt.close(figure)
    else:
        _, data, *_ = result
    assert data[FV.WS].dims == (
        (plane[1], plane[0]) if reduction == "mean" else (FC.STATE, plane[1], plane[0])
    )
    expected = 8.6 if reduction == "mean" else np.array([6.0, 8.0, 10.0])
    np.testing.assert_allclose(data[FV.WS].values[..., 0, 0], expected)


@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
@pytest.mark.parametrize("reduction", ["states", "mean"])
@pytest.mark.parametrize("data_format", ["xarray", "numpy"])
def test_flow_plot_data_reuses_reordered_precomputed_values(
    algorithm, monkeypatch, plane, reduction, data_format
):
    a, b = np.meshgrid([0.0, 20.0], [30.0, 40.0, 50.0], indexing="ij")
    points = np.full((6, 3), 90.0)
    points[:, "xyz".index(plane[0])] = a.ravel()
    points[:, "xyz".index(plane[1])] = b.ravel()
    order = [5, 1, 3, 0, 4, 2]
    values = np.array([6.0, 8.0, 10.0])[:, None] + np.arange(6)[None, :]
    precomputed = xr.Dataset(
        {
            FV.WS: ((FC.STATE, FC.POINT), values[:, order]),
            FV.WD: ((FC.STATE, FC.POINT), np.full((3, 6), 270.0)),
            FV.WEIGHT: ((FC.STATE,), [0.2, 0.3, 0.5]),
        },
        coords={
            FC.STATE: [10, 20, 30],
            FC.POINT: np.arange(6),
            **{
                variable: ((FC.POINT,), points[order, i])
                for i, variable in enumerate((FV.X, FV.Y, FV.H))
            },
        },
    )
    output = FlowPlots2D(
        plane=plane, reduction=reduction, data_format=data_format, plot=False
    )
    field_data = output._field_data
    calls = []

    def prepare_fields(self, *args, **kwargs):
        calls.append(None)
        return field_data(*args, **kwargs)

    monkeypatch.setattr(FlowPlots2D, "_field_data", prepare_fields)

    def forbidden(*args, **kwargs):
        raise AssertionError("Precomputed flow plots must use actual supplied data")

    monkeypatch.setattr(output, "get_calc_points", forbidden)
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        farm = algorithm.calc_farm(outputs="farm_results_all", finalize=False)
        monkeypatch.setattr(algorithm.states, "calculate", forbidden)
        _, data, *_ = algorithm.calc_outputs(
            outputs=output, farm_results=farm, point_results=precomputed
        )
    assert len(calls) == 1
    expected = values.reshape(3, 2, 3)
    if reduction == "mean":
        expected = np.einsum("s,sab->ab", [0.2, 0.3, 0.5], expected)
    if data_format == "xarray":
        actual = data[FV.WS].values
        expected = np.swapaxes(expected, -2, -1)
    else:
        actual = data[..., 0]
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("chunk_size", [1, 3])
@pytest.mark.parametrize("output_type", [SliceData, FlowPlots2D, SlicesData])
def test_mean_slice_worker_payload_has_no_state_frames(
    algorithm, monkeypatch, chunk_size, output_type
):
    kwargs = {"positions": [80.0, 100.0]} if output_type is SlicesData else {}
    if output_type is FlowPlots2D:
        kwargs["plot"] = False
    output = output_type(reduction="mean", grid_pars={"n_img_points": (2, 3)}, **kwargs)
    calculate = SliceData.calculate
    payloads = []
    block_sizes = []

    def capture(self, algo, mdata, fdata, tdata, model_results, chunk_results=None):
        result = calculate(
            self, algo, mdata, fdata, tdata, model_results, chunk_results
        )
        if tdata is not None:
            block_sizes.append(tdata.n_targets)
            return result
        shared = result[self._results_key]
        assert FC.STATE not in shared["coords"]
        payload = self._slice_chunk(shared)
        assert payload["points"].shape[0] == 1
        assert payload["states"].shape == (1,)
        assert payload["order"].size == 0
        assert payload["farm"] == {}
        assert set(payload["values"]) == set(self.fields)
        count = payload["points"].shape[1]
        for values in payload["values"].values():
            assert values.shape == (1, count)
        payloads.append(payload)
        return result

    monkeypatch.setattr(SliceData, "calculate", capture)
    with foxes.Engine.new(
        "numpy", chunk_size_states=chunk_size, chunk_size_points=2, verbosity=0
    ):
        algorithm.calc_farm(outputs=output)
    assert len(payloads) == (3 if chunk_size == 1 else 1)
    assert block_sizes and max(block_sizes) == 2
    assert sum(block_sizes) == sum(p["points"].shape[1] for p in payloads)


@pytest.mark.parametrize("aggregate_points", [None, "all"])
def test_generated_mean_siblings_share_each_target_block(
    algorithm, monkeypatch, aggregate_points
):
    get_point_data = PointResultsOutput._get_point_data
    farm_point_blocks = PointResultsOutput._farm_point_blocks
    block_sizes = []

    def forbid_history(self, algo, mdata, fdata, tdata):
        if tdata is None:
            pytest.fail("Compatible point means materialized a generated grid history")
        return get_point_data(self, algo, mdata, fdata, tdata)

    def capture(self, *args):
        for block in farm_point_blocks(self, *args):
            block_sizes.append(block.n_targets)
            yield block

    output = SliceData(
        variables=[FV.WD],
        aggregate_states=True,
        result_name="directions",
        grid_pars={"n_img_points": (2, 3)},
    )
    collector = PointResultsOutput(
        variables=[FV.WS], aggregate_states=True, aggregate_points=aggregate_points
    )
    monkeypatch.setattr(PointResultsOutput, "_get_point_data", forbid_history)
    monkeypatch.setattr(PointResultsOutput, "_farm_point_blocks", capture)
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        result = algorithm.calc_farm(outputs=[collector, output])
    key = FC.MEAN_TOTAL_POINT_RESULTS if aggregate_points else FC.MEAN_POINT_RESULTS
    np.testing.assert_allclose(result[key][FV.WS], 8.6)
    np.testing.assert_allclose(result["directions"][FV.WD], 270.0)
    assert block_sizes == [2] * 6


def test_mean_slice_keeps_only_explicitly_requested_state_labels(algorithm):
    output = SliceData(
        reduction="mean",
        states_sel=[30, 10],
        ret_states=True,
        grid_pars={"n_img_points": (2, 3)},
    )
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        data, states = algorithm.calc_farm(outputs=output)
    np.testing.assert_array_equal(states, [30, 10])
    np.testing.assert_allclose(data[FV.WS], 6.2)


@pytest.mark.parametrize("output_type", [SliceData, SlicesData, FlowPlots2D])
def test_slice_owns_flat_formatting_inputs(algorithm, monkeypatch, output_type):
    # Each family extends the slice lifecycle without copying formatting options.
    kwargs = {"positions": [80.0, 100.0]} if output_type is SlicesData else {}
    if output_type is FlowPlots2D:
        kwargs["plot"] = False
        kwargs["plot_pars"] = {"ax": object()}
    output = output_type(
        grid_pars={"n_img_points": (2, 3)},
        normalize={"x": 1000.0},
        normalize_v={FV.WS: 2.0},
        label_map={FV.WS: "speed"},
        vmin={FV.WS: 0.0},
        vmax={FV.WS: 20.0},
        **kwargs,
    )
    normalize, normalize_v = output.normalize, output.normalize_v
    label_map, write_pars = output.label_map, output.write_pars
    vmin, vmax = output.vmin, output.vmax
    format_payload = output.format_payload
    results_seen = []

    def format_selected(algo, payload, collected_results):
        assert output.running
        assert not hasattr(output, "normalize")
        assert not hasattr(output, "normalize_v")
        assert not hasattr(output, "label_map")
        assert not hasattr(output, "write_pars")
        assert not hasattr(output, "vmin")
        assert not hasattr(output, "vmax")
        assert collected_results[output.var("normalize")] is normalize
        assert collected_results[output.var("normalize_v")] is normalize_v
        assert collected_results[output.var("label_map")] is label_map
        assert collected_results[output.var("write_pars")] is write_pars
        assert collected_results[output.var("vmin")] is vmin
        assert collected_results[output.var("vmax")] is vmax
        if isinstance(output, FlowPlots2D):
            assert not hasattr(output, "plot_options")
            assert (
                collected_results[output.var("plot_options")]["ax"]
                is kwargs["plot_pars"]["ax"]
            )
        results_seen.append(collected_results)
        return format_payload(algo, payload, collected_results)

    monkeypatch.setattr(output, "format_payload", format_selected)
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        results = algorithm.calc_farm(outputs=output, ret_dict=True)
    assert len(results_seen) == 1
    assert set(results) == {output.result_name}
    assert set(results_seen[0]) == {output._results_key}
    assert output.normalize is normalize
    assert output.normalize_v is normalize_v
    assert output.label_map is label_map
    assert output.write_pars is write_pars
    assert output.vmin is vmin
    assert output.vmax is vmax


@pytest.mark.parametrize(
    "name,class_name",
    [
        ("farm_layout", "FarmLayoutOutput"),
        ("rose_plot", "RosePlotOutput"),
        ("states_rose_plot", "StatesRosePlotOutput"),
        ("wind_rose_bin_plot", "WindRoseBinPlot"),
        ("slice_data", "SliceData"),
        ("slices_data", "SlicesData"),
        ("flow_plot", "FlowPlots2D"),
    ],
)
def test_model_book_registers_adopted_outputs(name, class_name, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Model-book construction must not load or calculate outputs"
        )

    cls = getattr(foxes.models.outputs, class_name)
    monkeypatch.setattr(cls, "initialize", forbidden)
    monkeypatch.setattr(cls, "calculate", forbidden)
    output = foxes.ModelBook().outputs[name]
    assert type(output) is cls
    assert isinstance(output, foxes.core.Output)
    assert output.name == name
    assert not output.initialized
    assert not any(
        isinstance(value, (np.ndarray, xr.Dataset)) for value in vars(output).values()
    )


@pytest.mark.parametrize("name", ["slice_data", "slices_data", "flow_plot"])
@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
@pytest.mark.parametrize("reduction", ["states", "mean"])
def test_model_book_slice_factories(name, plane, reduction):
    book = foxes.ModelBook()
    output = book.outputs[f"{name}_{plane}_{reduction}"]
    assert type(output) is type(book.outputs[name])
    assert output.plane == plane
    assert output.reduction == reduction
    assert not output.initialized
    if name == "slices_data":
        assert output.positions == (100.0,)


@pytest.mark.parametrize("suffix", ["invalid_mean", "xy_invalid"])
@pytest.mark.parametrize("name", ["slice_data", "slices_data", "flow_plot"])
def test_model_book_slice_factories_reject_invalid_choices(name, suffix):
    with pytest.raises(KeyError):
        foxes.ModelBook().outputs[f"{name}_{suffix}"]


def test_model_book_output_presets_are_independent():
    first, second = foxes.ModelBook(), foxes.ModelBook()
    first.outputs["slice_data"].grid_pars = {"n_img_points": (2, 3)}
    assert second.outputs["slice_data"].grid_pars is None
    assert first.outputs["slice_data_xz_mean"] is not first.outputs["slice_data"]
    assert first.outputs["states_rose_plot"].location == (0.0, 0.0, 100.0)
    assert first.outputs["wind_rose_bin_plot"].variable == FV.P
    assert first.outputs["wind_rose_bin_plot"].ws_bins == (0, 5, 10, 15, 20, 25)


def test_model_book_lists_adopted_output_factories(capsys):
    foxes.ModelBook().print_toc(subset=["outputs"])
    contents = capsys.readouterr().out
    for prefix in ("slice_data", "slices_data", "flow_plot"):
        assert f"{prefix}_<plane>_<reduction>" in contents
    assert "states_rose_plot: StatesRosePlotOutput" in contents
    assert "wind_rose_bin_plot: WindRoseBinPlot" in contents


def test_model_book_adopted_outputs_run_by_name(algorithm):
    # Configure the named instances before initialization, then retain list dispatch.
    output = algorithm.mbook.outputs["slice_data_xz_mean"]
    output.grid_pars = {"n_img_points": (2, 3)}
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        results = algorithm.calc_farm(
            outputs=["farm_results_all", "slice_data_xz_mean"]
        )
    np.testing.assert_allclose(results[output.result_name][FV.WS], 8.6)


def test_iterative_named_output_reuses_supplied_farm_results(algorithm, monkeypatch):
    algorithm.farm.turbines[0].models = ["NREL5MW"]
    algo = foxes.algorithms.Iterative(
        algorithm.farm,
        algorithm.states,
        wake_models=[],
        rotor_model="centre",
        mbook=algorithm.mbook,
        mod_cutin={"modify_ct": False},
        verbosity=0,
    )
    algo.mbook.outputs["selected_power"] = FarmResultsOutput(variables=[FV.P])
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        farm = algo.calc_farm(outputs="farm_results_all", finalize=False)
        farm[FV.P].values[:, 0] = [3.0, 7.0, 19.0]

        def forbidden(*args, **kwargs):
            raise AssertionError("Output-only runs must not recalculate supplied data")

        monkeypatch.setattr(algo.states, "calculate", forbidden)
        result = algo.calc_outputs(
            outputs="selected_power", farm_results=farm, states_sel=[10, 30]
        )
    np.testing.assert_allclose(result[FV.P].values[:, 0], [3.0, 19.0])


@pytest.mark.parametrize("states_sel", [None, [30, 10]])
def test_iterative_calc_outputs_calculates_missing_farm_results(algorithm, states_sel):
    algorithm.farm.turbines[0].models = ["NREL5MW"]
    algo = foxes.algorithms.Iterative(
        algorithm.farm,
        algorithm.states,
        wake_models=[],
        mod_cutin={"modify_ct": False},
        verbosity=0,
    )
    output = PointCalculator(points=[[0.0, 0.0, 90.0], [50.0, 0.0, 90.0]])
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=1, verbosity=0
    ):
        result = algo.calc_outputs(outputs=output, states_sel=states_sel)
    labels = [10, 20, 30] if states_sel is None else states_sel
    np.testing.assert_array_equal(result[FC.STATE], labels)
    np.testing.assert_allclose(result[FV.WS][:, 0], 4 + np.asarray(labels) / 5)


def test_generated_rotated_slice_at_map_scale(algorithm):
    algorithm.farm.turbines[0].xy[:] = [400_000.0, 6_100_000.0]
    output = SliceData(
        plane="xz",
        ret_grid=True,
        grid_pars={"x_direction": 230.0, "n_img_points": (3, 5)},
    )
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        result, (x, y, z, points) = algorithm.calc_farm(outputs=output)
    assert result[FV.WS].dims == (FC.STATE, "z", "x")
    assert result[FV.WS].shape == (3, 5, 3)
    assert points.shape == (15, 3)
    np.testing.assert_array_equal(result["x"], x)
    np.testing.assert_array_equal(result["z"], z)
    np.testing.assert_allclose(
        y, np.dot([400_000.0, 6_100_000.0], foxes.utils.wd2uv(140.0)), rtol=0, atol=1e-8
    )
    np.testing.assert_allclose(result[FV.WS].values[:, 0, 0], [6.0, 8.0, 10.0])


@pytest.mark.parametrize("plane", ["xz", "yz"])
@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.parametrize("invalid", [False, True])
def test_rotated_slices_match_map_scale_coordinates(
    algorithm, plane, multiple, invalid
):
    source = _precomputed_slice_points()
    angle = 230.0
    along = foxes.utils.wd2uv(angle)
    across = np.array([-along[1], along[0]])
    ia, ic = (0, 1) if plane == "xz" else (1, 0)
    basis = (along, across)
    centre = np.array([400_000.0, 6_100_000.0])
    horizontal = centre @ basis[ia] + np.array([-200.0, 0.0, 200.0])
    heights = np.array([50.0, 90.0])
    positions = centre @ basis[ic] + np.array([100.0, -100.0])[: 2 if multiple else 1]
    h, z = np.meshgrid(horizontal, heights, indexing="ij")
    xy = np.concatenate(
        [
            h.ravel()[:, None] * basis[ia] + position * basis[ic]
            for position in positions
        ]
    )
    if invalid:
        xy[0] += 0.01 * basis[ic if not multiple else ia]
    else:
        # A few ulps of world-coordinate roundoff must not split a grid line.
        xy[0] = np.nextafter(xy[0], np.inf)
    n_points = len(xy)
    order = np.random.default_rng(42).permutation(n_points)
    points = xr.Dataset(
        {FV.WS: ((FC.STATE, FC.POINT), source[FV.WS].values[:, :1] + order)},
        coords={
            FC.STATE: source[FC.STATE],
            FC.POINT: np.arange(n_points),
            FV.X: (FC.POINT, xy[order, 0]),
            FV.Y: (FC.POINT, xy[order, 1]),
            FV.H: (FC.POINT, np.tile(z.ravel(), len(positions))[order]),
        },
    )
    options = dict(plane=plane, grid_pars={"x_direction": angle})
    output = (
        SlicesData(positions=positions, **options) if multiple else SliceData(**options)
    )
    with foxes.Engine.new("numpy", chunk_size_points=2, verbosity=0):
        if invalid:
            with pytest.raises(ValueError, match="rectangular"):
                algorithm.calc_outputs(outputs=output, point_results=points)
            return
        result = algorithm.calc_outputs(outputs=output, point_results=points)
    np.testing.assert_allclose(result[plane[0]], horizontal, atol=1e-8, rtol=0)
    np.testing.assert_array_equal(result["z"], heights)
    expected = source[FV.WS].values[:, :1] + np.arange(n_points)
    if multiple:
        normal = "xy"[ic]
        np.testing.assert_array_equal(result[normal], positions)
        actual = result[FV.WS].transpose(FC.STATE, normal, plane[0], "z")
    else:
        actual = result[FV.WS].transpose(FC.STATE, plane[0], "z")
    np.testing.assert_array_equal(actual.values.reshape(3, -1), expected)
