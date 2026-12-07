"""Contract, numerical and compact-payload checks for the final output adoption."""

import json
import pickle
from functools import partial
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.input.yaml.dict import read_dict, run_outputs
from foxes.models.outputs import (
    FarmLayoutOutput,
    FarmResultsChunkWriter,
    FarmResultsCountWriter,
    FarmResultsPeriodWriter,
    FarmResultsWriter,
    PointResultsCountWriter,
    PointResultsPeriodWriter,
    FlowAnimation,
    FlowPlots2D,
    FlowTurbineAnimation,
    PointCalculator,
    RosePlotOutput,
    RotorPointPlot,
    SliceData,
    SlicesData,
    StateTurbineMap,
    StateTurbinePlot,
    StateTurbineTable,
    StatesRosePlotOutput,
    TurbineTypeCurves,
    WindRoseBinPlot,
    grids,
)
from foxes.utils import Dict


@pytest.mark.parametrize("configured", [None, 2])
def test_yaml_engine_inherits_quiet_level_without_overriding_options(
    algorithm, configured
):
    options = {} if configured is None else {"verbosity": configured}
    definition = Dict(engine=Dict(engine_type="numpy", **options))
    _, engine = read_dict(definition, algo=algorithm, verbosity=0)
    assert engine.verbosity == (0 if configured is None else configured)
    assert "verbosity" not in definition


@pytest.mark.parametrize(
    "cls,parameters",
    [
        (FarmResultsWriter, {"file_name": "data.nc"}),
        (StateTurbineTable, {"to_file": "data.nc"}),
        (PointCalculator, {"to_file": "data.nc", "points": [[0, 0, 90]]}),
        (SliceData, {"to_file": "data.nc", "data_format": "xarray"}),
        (SlicesData, {"to_file": "data.nc", "positions": [80, 90]}),
        (FarmResultsCountWriter, {"base_name": "data", "n_states_per_file": 2}),
        (FarmResultsChunkWriter, {"base_name": "data"}),
        (FarmResultsPeriodWriter, {"base_name": "data", "period": "day"}),
    ],
)
@pytest.mark.parametrize("explicit", [None, 1])
def test_netcdf_writers_inherit_verbosity_and_preserve_explicit_choice(
    algorithm, tmp_path, capsys, cls, parameters, explicit
):
    algorithm.states = foxes.input.states.StatesTable(
        pd.DataFrame(
            {FV.WS: [6, 8, 10, 12, 14]},
            index=pd.date_range("2020", periods=5),
        ),
        output_vars=[FV.WS, FV.WD, FV.TI, FV.RHO],
        fixed_vars={FV.WD: 270.0, FV.TI: 0.08, FV.RHO: 1.225},
    )
    options = {} if explicit is None else {"verbosity": explicit}
    key = (
        "write_nc_pars"
        if "base_name" in parameters or cls is FarmResultsWriter
        else "write_pars"
    )
    output = cls(**parameters, **{key: options}, out_dir=tmp_path)
    if isinstance(output, SliceData):
        output.grid_pars = {"n_img_points": (2, 2)}
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        algorithm.calc_farm(outputs=output)
    assert list(tmp_path.glob("*.nc"))
    text = capsys.readouterr().out
    assert ("Writing file" in text) == (explicit == 1)


@pytest.mark.parametrize("positional", [False, True])
def test_yaml_pyplot_savefig_resolves_output_directory(
    tmp_path, monkeypatch, positional
):
    from foxes.config import config

    monkeypatch.setitem(config, FC.OUTPUT_DIR, tmp_path)
    options = {"args": ["saved.png"]} if positional else {"fname": "saved.png"}
    definition = Dict(
        outputs=[
            Dict(
                output_type="plt",
                functions=[
                    Dict(function="figure", result_labels="$fig"),
                    Dict(function="savefig", **options),
                    Dict(function="close", args=["$fig"]),
                ],
            )
        ]
    )
    results, storage = run_outputs(definition, verbosity=0)
    assert (tmp_path / "saved.png").stat().st_size
    assert storage["$fig"].number not in plt.get_fignums()
    assert len(results[0][1]) == 3


@pytest.mark.parametrize("name", ["does_not_exist", "_get_backend_mod", "rcParams"])
def test_yaml_pyplot_rejects_nonpublic_or_noncallable_functions(name):
    definition = Dict(
        outputs=[Dict(output_type="plt", functions=[Dict(function=name)])]
    )
    with pytest.raises(ValueError, match="public Matplotlib function"):
        run_outputs(definition, verbosity=0)


def test_yaml_pyplot_requires_matplotlib_objects_and_matching_phase():
    definition = Dict(
        outputs=[Dict(output_type="plt", functions=[Dict(function="figure")])]
    )
    results, _ = run_outputs(definition, with_engine=True, verbosity=0)
    assert results[0][1] is None
    with pytest.raises(TypeError, match="Matplotlib artist"):
        run_outputs(
            Dict(outputs=[Dict(object="$data", functions=[])]),
            results_storage=Dict({"$data": xr.Dataset()}),
            verbosity=0,
        )


def test_table_name_map_can_include_unselected_fields(algorithm):
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        table = algorithm.calc_farm(
            outputs=StateTurbineTable(
                variables=[FV.P],
                name_map={FV.P: "power", FV.REWS: "speed", FC.STATE: "time"},
            )
        )
    assert set(table.data_vars) == {"power"}
    np.testing.assert_array_equal(table.time, [10, 20, 30, 40, 50])


@pytest.mark.parametrize(
    "points", [[], [[0, 1]], [[0, np.nan, 3]], np.zeros((2, 1, 3))]
)
def test_invalid_point_coordinates_fail_contextually(algorithm, points):
    with pytest.raises(ValueError, match="coordinates"):
        algorithm.calc_outputs(outputs=PointCalculator(points=points))


def test_point_mean_requires_positive_weights(algorithm):
    point_data = xr.Dataset(
        {
            FV.WS: ((FC.STATE, FC.POINT), np.ones((5, 1))),
            FV.X: (FC.POINT, [0.0]),
            FV.Y: (FC.POINT, [0.0]),
            FV.H: (FC.POINT, [90.0]),
        },
        coords={FC.STATE: [10, 20, 30, 40, 50], FC.POINT: [0]},
    )
    farm_data = xr.Dataset(
        {FV.WEIGHT: (FC.STATE, np.zeros(5))},
        coords={FC.STATE: point_data[FC.STATE], FC.TURBINE: [0, 1]},
    )
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        with pytest.raises(ValueError, match="positive.*total weight"):
            algorithm.calc_outputs(
                outputs=PointCalculator(states_mean=True),
                farm_results=farm_data,
                point_results=point_data,
            )


def _snapshot(output):
    return pickle.dumps(
        {key: value for key, value in vars(output).items() if key != "calculate"}
    )


class _ParentOnlyFigure:
    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        raise AssertionError("parent-only figure reached worker serialization")


def _axis_title(index, state, *, ax):
    return ax.get_title() or f"State {state}"


def _configured_plot(output_type, fig, ax, **kwargs):
    constructors = {
        "layout": (FarmLayoutOutput, {"parameters": {"fig": fig, "ax": ax}}),
        "rose": (RosePlotOutput, {"plot_pars": {"ax": ax}}),
        "states_rose": (
            StatesRosePlotOutput,
            {"point": [0, 0, 90], "plot_pars": {"ax": ax}},
        ),
        "bins": (
            WindRoseBinPlot,
            {"variable": FV.P, "ws_bins": [0, 20], "plot_pars": {"ax": ax}},
        ),
        "rotor": (RotorPointPlot, {"plot_pars": {"fig": fig, "ax": ax}}),
        "map": (StateTurbineMap, {"plot_pars": {"ax": ax}}),
        "curves": (TurbineTypeCurves, {"plot_pars": {"axs": [ax, ax]}}),
        "flow": (
            FlowPlots2D,
            {
                "plot_pars": {"fig": fig, "ax": ax},
                "grid_pars": {"n_img_points": (2, 2)},
            },
        ),
        "animation": (
            FlowAnimation,
            {
                "plot_pars": {"title": partial(_axis_title, ax=ax)},
                "grid_pars": {"n_img_points": (2, 2)},
            },
        ),
        "turbine_animation": (
            FlowTurbineAnimation,
            {
                "plot_pars": {"title": partial(_axis_title, ax=ax)},
                "grid_pars": {"n_img_points": (2, 2)},
            },
        ),
    }
    cls, parameters = constructors[output_type]
    return cls(**parameters, **kwargs)


@pytest.mark.parametrize(
    "output_type",
    [
        "layout",
        "rose",
        "states_rose",
        "bins",
        "rotor",
        "map",
        "curves",
        "flow",
        "animation",
        "turbine_animation",
    ],
)
def test_plot_configuration_stays_out_of_running_models(
    algorithm, tmp_path, output_type
):
    # A non-serializable figure graph exposes even indirect worker references.
    fig, ax = plt.subplots()
    fig._foxes_parent_only = _ParentOnlyFigure()
    output = _configured_plot(output_type, fig, ax, out_dir=tmp_path)
    stash = {}
    try:
        algorithm.initialize()
        algorithm.init_model(output)
        initial = output.get_initial_collected_results(algorithm)
        original = {output.unvar(key): value for key, value in initial.items()}
        assert all(getattr(output, name) is value for name, value in original.items())
        with foxes.Engine.new("numpy", verbosity=0):
            output.set_running(algorithm, stash)
            try:
                assert len(pickle.dumps(output)) < 32768
                assert all(not hasattr(output, name) for name in original)
            finally:
                output.unset_running(algorithm, stash)
        assert all(getattr(output, name) is value for name, value in original.items())
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "output",
    [
        StateTurbineTable(name_map={f"unused_{i}": str(i) for i in range(5000)}),
        StateTurbineMap(isel={FC.STATE: np.zeros(20000, dtype=int)}),
        TurbineTypeCurves(sel={FC.STATE: np.zeros(20000, dtype=int)}),
        SliceData(label_map={f"unused_{i}": str(i) for i in range(5000)}),
        FlowPlots2D(normalize={f"unused_{i}": 1.0 for i in range(5000)}),
        FarmResultsWriter("farm.nc", write_nc_pars={"engine": _ParentOnlyFigure()}),
        FarmResultsCountWriter(
            "farm", 2, write_nc_pars={"engine": _ParentOnlyFigure()}
        ),
        FarmResultsPeriodWriter(
            "farm", period="day", write_nc_pars={"engine": _ParentOnlyFigure()}
        ),
        PointResultsCountWriter(
            "point", 2, write_nc_pars={"engine": _ParentOnlyFigure()}
        ),
        PointResultsPeriodWriter(
            "point", period="day", write_nc_pars={"engine": _ParentOnlyFigure()}
        ),
    ],
)
def test_parent_format_and_buffered_writer_options_are_not_serialized(
    algorithm, output
):
    # Large formatting dictionaries and parent-only writer options stay on the parent.
    algorithm.initialize()
    algorithm.init_model(output)
    initial = output.get_initial_collected_results(algorithm)
    original = {output.unvar(key): value for key, value in initial.items()}
    stash = {}
    with foxes.Engine.new("numpy", verbosity=0):
        output.set_running(algorithm, stash)
        try:
            assert len(pickle.dumps(output)) < 32768
            assert all(not hasattr(output, key) for key in original)
        finally:
            output.unset_running(algorithm, stash)
    assert all(getattr(output, key) is value for key, value in original.items())


@pytest.mark.parametrize(
    "output",
    [
        FarmResultsCountWriter("farm", 2),
        FarmResultsPeriodWriter("farm", period="day"),
        PointResultsCountWriter("point", 2),
        PointResultsPeriodWriter("point", period="day"),
    ],
)
def test_empty_buffered_writer_consumes_private_initial_results(algorithm, output):
    # Empty runs do not write files or leak their parent-only configuration.
    initial = output.get_initial_collected_results(algorithm)
    results = output.finalize_results(algorithm, 0, 0, initial)
    assert not results
    assert not initial


@pytest.mark.parametrize("backend", ["numpy", "process"])
@pytest.mark.parametrize("entry", ["calc_farm", "calc_outputs"])
def test_single_file_writer_fresh_and_supplied_results(
    algorithm, tmp_path, backend, entry, monkeypatch
):
    # Native state/spatial reductions must match a collector across execution paths.
    parameters = dict(
        variables=[FV.CAP, FV.YLD, FV.AMB_YLD, FV.EFF, FV.CAPF, FV.AMB_CAPF],
        aggregate_turbines="all",
        aggregate_states=True,
        out_dir=tmp_path,
    )
    collector = foxes.models.outputs.FarmResultsOutput(**parameters)
    writer = FarmResultsWriter("summary.nc", **parameters)
    with foxes.Engine.new(backend, n_procs=2, chunk_size_states=2, verbosity=0):
        farm = None
        if entry == "calc_outputs":
            farm = algorithm.calc_farm(
                outputs=foxes.models.outputs.FarmResultsOutput(
                    variables=[*parameters["variables"], FV.P, FV.AMB_P, FV.WEIGHT]
                ),
                finalize=False,
            )

            def no_physics(*args, **kwargs):
                raise AssertionError("Supplied results must not rerun farm physics")

            monkeypatch.setattr(foxes.algorithms.Downwind, "calc_farm", no_physics)
        options = {} if farm is None else {"farm_results": farm}
        result = getattr(algorithm, entry)(
            outputs=[writer, collector], ret_dict=True, **options
        )
    assert set(result) == {FC.MEAN_TOTAL_FARM_RESULTS}
    with xr.open_dataset(tmp_path / "summary.nc") as written:
        xr.testing.assert_identical(written, result[FC.MEAN_TOTAL_FARM_RESULTS])


@pytest.mark.parametrize("backend", ["numpy", "process"])
@pytest.mark.parametrize(
    "output_type",
    ["layout", "rose", "states_rose", "bins", "rotor", "map", "curves", "flow"],
)
def test_parent_figures_are_reused_without_serialization(
    algorithm, tmp_path, backend, output_type
):
    # Real process dispatch must reuse the parent's axes, not a deserialized copy.
    polar = output_type in ("rose", "states_rose", "bins")
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"} if polar else {})
    fig._foxes_parent_only = _ParentOnlyFigure()
    output = _configured_plot(output_type, fig, ax, out_dir=tmp_path)
    configuration = (
        "parameters"
        if output_type == "layout"
        else "plot_options"
        if output_type == "flow"
        else "plot_pars"
    )
    original = getattr(output, configuration)
    try:
        with foxes.Engine.new(backend, n_procs=2, chunk_size_states=2, verbosity=0):
            results = algorithm.calc_farm(outputs=[output], ret_dict=True)
        assert set(results) == {output.result_name}
        result = results[output.result_name]
        if output_type == "flow":
            assert result is fig
        elif output_type == "rotor":
            assert result.axes is ax
        elif polar:
            assert result[0] is ax
        elif output_type == "curves":
            assert all(axis is ax for axis in result)
        else:
            assert result is ax
        assert getattr(output, configuration) is original
    finally:
        plt.close(fig)


@pytest.mark.parametrize("backend", ["numpy", "process"])
@pytest.mark.parametrize("failure", ["worker", "finalize"])
def test_plot_configuration_is_restored_on_failure(
    algorithm, tmp_path, backend, failure
):
    # Both scientific and rendering failures release parent-only configuration.
    fig, ax = plt.subplots()
    fig._foxes_parent_only = _ParentOnlyFigure()
    output = (
        WindRoseBinPlot("unavailable", [0, 20], plot_pars={"ax": ax}, out_dir=tmp_path)
        if failure == "worker"
        else RotorPointPlot(plot_pars={"ax": ax, "marker": "invalid"}, out_dir=tmp_path)
    )
    original = output.plot_pars
    try:
        with foxes.Engine.new(backend, n_procs=2, chunk_size_states=2, verbosity=0):
            with pytest.raises(
                KeyError if failure == "worker" else ValueError,
                match="unavailable" if failure == "worker" else "marker",
            ):
                algorithm.calc_farm(outputs=output)
        assert output.plot_pars is original and output.plot_pars["ax"] is ax
        assert not output.running and not algorithm.running
    finally:
        plt.close(fig)


@pytest.fixture
def algorithm():
    states = foxes.input.states.StatesTable(
        pd.DataFrame(
            {FV.WS: [6.0, 8.0, 10.0, 12.0, 14.0], FV.WEIGHT: [0.1, 0.2, 0.0, 0.3, 0.4]},
            index=[10, 20, 30, 40, 50],
        ),
        output_vars=[FV.WS, FV.WD, FV.TI, FV.RHO],
        fixed_vars={FV.WD: 270.0, FV.TI: 0.08, FV.RHO: 1.225},
    )
    farm = foxes.WindFarm()
    for index in range(2):
        farm.add_turbine(
            foxes.Turbine(
                [index * 500.0, 0.0],
                name=f"Turbine {index}",
                turbine_models=["NREL5MW"],
            ),
            verbosity=0,
        )
    return foxes.algorithms.Downwind(farm, states, wake_models=[], verbosity=0)


@pytest.mark.parametrize(
    "name",
    [
        "state_turbine_map",
        "state_turbine_table",
        "point_calculator",
        "rotor_point_plot",
        "turbine_type_curves",
    ],
)
def test_remaining_model_book_presets_execute(algorithm, name, tmp_path):
    output = algorithm.mbook.outputs[name]
    output.nofig = True
    output.show = False
    if name in ("state_turbine_map", "rotor_point_plot", "turbine_type_curves"):
        output.plot = False
    if name == "point_calculator":
        output.points = [[0.0, 0.0, 90.0]]
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        result = algorithm.calc_farm(outputs=name)
    assert isinstance(result, xr.Dataset)
    assert "plt" not in algorithm.mbook.outputs


def test_state_turbine_plot_reuses_supplied_results_and_axes(algorithm, monkeypatch):
    field = xr.Dataset(
        {FV.REWS: ((FC.STATE, FC.TURBINE), [[7.0, 6.0], [8.0, 7.0]])},
        coords={FC.STATE: pd.date_range("2020", periods=2)},
    )
    name = "state_turbine_plot"
    assert isinstance(algorithm.mbook.outputs[name], StateTurbinePlot)
    fig, ax = plt.subplots()
    options = {"ax": ax, "linestyle": "--"}
    algorithm.mbook.outputs[name] = StateTurbinePlot(turbines=[1, 0], plot_pars=options)

    def unexpected_calculation(*args, **kwargs):
        pytest.fail("The plot must not rerun farm or point physics")

    monkeypatch.setattr(algorithm, "calc_farm", unexpected_calculation)
    monkeypatch.setattr(algorithm, "calc_points", unexpected_calculation)
    try:
        with foxes.Engine.new("numpy", verbosity=0):
            result = algorithm.calc_outputs(outputs=name, farm_results=field)
        assert result is ax
        assert ax.get_xlabel() == "State"
        assert ax.get_ylabel() == "REWS [m/s]"
        assert [line.get_label() for line in ax.lines] == ["Turbine 1", "Turbine 0"]
        for line, values in zip(ax.lines, [[6, 7], [7, 8]], strict=True):
            np.testing.assert_array_equal(line.get_xdata(), [0, 1])
            np.testing.assert_array_equal(line.get_ydata(), values)
            assert line.get_linestyle() == "--"
        assert options == {"ax": ax, "linestyle": "--"}
    finally:
        plt.close(fig)


def test_layout_automatic_canvas_has_pixel_budget(algorithm):
    from foxes.models.outputs._layout_rendering import _get_auto_figsize

    points = np.array([[0.0, 0.0, 90.0], [20_000.0, 0.0, 90.0]])
    with plt.rc_context({"figure.dpi": 100, "savefig.dpi": 200}):
        with pytest.warns(UserWarning, match="smallest rotor"):
            size = _get_auto_figsize(
                algorithm.farm,
                None,
                algorithm,
                None,
                points,
                False,
                1.0,
            )
    pixels = np.asarray(size) * 200
    assert np.prod(pixels) <= 16_000_000 + 1e-6
    assert pixels[0] / pixels[1] == pytest.approx(2)

    with plt.rc_context({"figure.dpi": 1200, "figure.figsize": (6, 4)}):
        size = _get_auto_figsize(
            algorithm.farm, None, algorithm, None, np.empty((0, 3)), False
        )
    assert np.prod(np.asarray(size) * 1200) <= 16_000_000 + 1e-6
    assert size[0] / size[1] == pytest.approx(1.5)


def test_geographic_xyh_columns_match_header(tmp_path):
    from foxes.models.outputs._layout import _write_xyh

    farm = SimpleNamespace(
        name="geographic",
        n_turbines=1,
        turbines=[foxes.Turbine([432_890.0, 5_872_738.0], H=90.0)],
        lonlat=np.array([[8.0, 53.0]]),
        has_lonlat=lambda: True,
    )
    path = tmp_path / "layout.xyh"
    _write_xyh(farm, None, None, FarmLayoutOutput(operation="write_xyh"), str(path))
    assert path.read_text().splitlines()[0] == "# lon lat x y h"
    np.testing.assert_array_equal(np.loadtxt(path), [8, 53, 432_890, 5_872_738, 90])


def test_layout_json_round_trip_preserves_duplicate_names(algorithm, tmp_path):
    from foxes.input.farm_layout import add_from_json

    for turbine, turbine_id in zip(algorithm.farm.turbines, [12, 4]):
        turbine.index = turbine_id
        turbine.name = "T01"
    output = FarmLayoutOutput(
        operation="write_json",
        parameters={"file_name": "layout.json"},
        out_dir=tmp_path,
    )
    with foxes.Engine.new("numpy", verbosity=0):
        algorithm.calc_outputs(outputs=output)
    path = tmp_path / "layout.json"
    records = json.loads(path.read_text())[algorithm.farm.name]["turbines"]
    assert list(records) == ["0", "1"]
    assert [record["name"] for record in records.values()] == ["T01", "T01"]

    path.write_text(
        json.dumps(
            {
                algorithm.farm.name: {
                    "turbines": {
                        "1": records["1"],
                        "0": records["0"],
                    }
                }
            }
        )
    )
    loaded = foxes.WindFarm()
    add_from_json(loaded, str(path), verbosity=0)
    assert loaded.name == algorithm.farm.name
    assert loaded.turbine_names == ["T01", "T01"]
    assert [t.index for t in loaded.turbines] == [12, 4]
    np.testing.assert_array_equal([t.xy for t in loaded.turbines], [[0, 0], [500, 0]])

    path.write_text(json.dumps({loaded.name: {"0": records["0"]}}))
    with pytest.raises(ValueError, match="Legacy name-keyed layouts must be converted"):
        add_from_json(loaded, str(path), verbosity=0)
    assert loaded.n_turbines == 2

    records["1"]["UTMX"] = "500"
    path.write_text(json.dumps({"invalid farm": {"turbines": records}}))
    with pytest.raises(ValueError, match="position 1.*'UTMX'"):
        add_from_json(loaded, str(path), verbosity=0)
    assert loaded.n_turbines == 2
    assert loaded.name == algorithm.farm.name

    original = path.read_bytes()
    algorithm.farm.turbines[0].xy[0] = np.nan
    with foxes.Engine.new("numpy", verbosity=0):
        with pytest.raises(ValueError, match="Layout JSON requires finite coordinates"):
            algorithm.calc_outputs(outputs=output)
    assert path.read_bytes() == original


@pytest.mark.parametrize("engine", ["numpy", "threads", "process"])
@pytest.mark.parametrize("entry", ["calc_farm", "calc_outputs", "calc_points"])
@pytest.mark.parametrize("mean", [False, True])
def test_point_entry_points_and_worker_reduction(
    algorithm, engine, entry, mean, monkeypatch
):
    points = np.array([[i * 100.0, 0.0, 90.0] for i in range(5)])
    output = PointCalculator(points=points, states_mean=mean, weight_turbine=1)
    original = output.calculate
    payloads = []

    def collect(algo, mdata, fdata, tdata, *args, **kwargs):
        before = _snapshot(output)
        results = original(algo, mdata, fdata, tdata, *args, **kwargs)
        assert _snapshot(output) == before
        assert mdata.n_states <= 2 and mdata.n_chunks_states == 3
        if entry == "calc_farm":
            assert mdata.n_chunks_points == 1
            targets = mdata.extra_data[FC.POINT_RESULTS][FC.TARGETS]
            assert targets.strides[0] == 0
            assert np.shares_memory(targets, points)
        else:
            assert tdata.n_targets <= 2 and mdata.n_chunks_points == 3
            if tdata.n_states > 1:
                assert tdata[FC.TARGETS].strides[0] == 0
        payload = results[output._results_key]
        if mean:
            assert payload["data_vars"][FV.WS][1].shape[-1] == 1
            assert FC.STATE not in payload["coords"]
        payloads.append(payload)
        return results

    if engine != "process":
        monkeypatch.setattr(output, "calculate", collect)
    with foxes.Engine.new(
        engine, n_procs=2, chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        if entry == "calc_farm":
            result = algorithm.calc_farm(outputs=output)
        else:
            farm = algorithm.calc_farm(outputs="farm_results_all", finalize=False)
            if entry == "calc_outputs":
                result = algorithm.calc_outputs(outputs=output, farm_results=farm)
            else:
                result = algorithm.calc_points(farm, points=points, outputs=output)
    if engine != "process":
        assert len(payloads) == (3 if entry == "calc_farm" else 9)
    if mean:
        assert result[FV.WS].dims == (FC.POINT,)
        np.testing.assert_allclose(result[FV.WS], 11.4)
    else:
        assert result[FV.WS].dims == (FC.STATE, FC.POINT)
        np.testing.assert_allclose(result[FV.WS][:, 0], [6, 8, 10, 12, 14])
    assert result.x.dims == (FC.POINT,)
    np.testing.assert_allclose(result.x, points[:, 0])
    assert output.points is points


@pytest.mark.parametrize("entry", ["calc_points", "calc_outputs"])
def test_supplied_points_skip_unused_coordinate_configuration(
    algorithm, monkeypatch, entry
):
    points = np.array([[25.0, 0.0, 90.0]])
    unused = np.array([[np.nan, 0.0, 90.0]])
    calculator = PointCalculator(points=unused)
    slice_data = SliceData(grid_pars={"n_img_points": (2, 2)})

    def forbidden(*args, **kwargs):
        raise AssertionError("Supplied targets must not generate a slice grid")

    monkeypatch.setattr(grids, "get_grid_xy", forbidden)
    original = calculator.calculate

    def calculate(algo, mdata, fdata, tdata, *args, **kwargs):
        assert calculator.running
        assert calculator.points is None
        assert FC.POINTS not in mdata and FC.POINTS not in mdata.extra_data
        return original(algo, mdata, fdata, tdata, *args, **kwargs)

    monkeypatch.setattr(calculator, "calculate", calculate)
    outputs = [calculator, slice_data]
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        farm = algorithm.calc_farm(outputs="farm_results_all", finalize=False)
        if entry == "calc_points":
            result = algorithm.calc_points(farm, points, outputs=outputs)
        else:
            precomputed = algorithm.calc_points(farm, points, finalize=False)
            result = algorithm.calc_outputs(
                outputs=outputs, farm_results=farm, point_results=precomputed
            )
    np.testing.assert_array_equal(result[calculator.result_name].x, points[:, 0])
    assert calculator.points is unused


@pytest.mark.parametrize("engine", ["numpy", "process"])
def test_dynamic_points_follow_selected_state_order_across_runs(algorithm, engine):
    points = np.zeros((5, 3, 3), dtype=np.float32)
    points[..., 0] = np.arange(15).reshape(5, 3)
    points[..., 2] = 90.0
    output = PointCalculator(points=points)
    state_labels = [50, 10, 30]
    with foxes.Engine.new(
        engine, n_procs=2, chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        algorithm.initialize()
        # Scientific inputs can have a point axis and only horizontal coordinates.
        coords = algorithm.loaded_data["coords"]
        coords[FC.POINT] = np.arange(4)
        coords[FC.XYH] = ["x", "y"]
        assert output.get_calc_points(algorithm) is points
        generated = algorithm.calc_farm(
            outputs=output, sel={FC.STATE: state_labels}, finalize=False
        )
        loaded = algorithm.loaded_data
        assert FC.POINTS not in loaded["coords"]
        assert FC.POINTS not in loaded["data_vars"]
        supplied = algorithm.calc_outputs(outputs=output, states_sel=state_labels)
    np.testing.assert_array_equal(generated[FC.STATE], state_labels)
    np.testing.assert_array_equal(generated.x, points[[4, 0, 2], :, 0])
    xr.testing.assert_identical(supplied, generated)
    assert output.points is points


@pytest.mark.parametrize("mean", [False, True])
def test_dynamic_point_coordinates_and_file(algorithm, tmp_path, mean):
    points = np.zeros((5, 3, 3))
    points[..., 0] = np.arange(5)[:, None] * 100.0
    points[..., 2] = 90.0
    output = PointCalculator(
        points=points,
        states_mean=mean,
        to_file="points.nc",
        write_pars={"verbosity": 0},
        out_dir=tmp_path,
    )
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        result = algorithm.calc_farm(outputs=output)
    if mean:
        np.testing.assert_allclose(result.x, 270.0)
    else:
        np.testing.assert_allclose(result.x, points[..., 0])
    with xr.open_dataset(tmp_path / "points.nc") as written:
        xr.testing.assert_allclose(written, result)


def test_precomputed_points_retain_order_and_ignore_zero_weight_nan(algorithm):
    farm = xr.Dataset(
        {
            FV.WEIGHT: (
                (FC.STATE, FC.TURBINE),
                np.array([[1.0, 0.0], [1.0, 2.0], [1.0, 0.0], [1.0, 3.0], [1.0, 5.0]]),
            )
        },
        coords={FC.STATE: [10, 20, 30, 40, 50], FC.TURBINE: [0, 1]},
    )
    values = np.array([np.nan, 8.0, np.nan, 12.0, 14.0])[:, None] * np.ones((1, 3))
    points = xr.Dataset(
        {
            FV.WS: ((FC.STATE, FC.POINT), values),
            FV.X: (FC.POINT, [20.0, 0.0, 10.0]),
            FV.Y: (FC.POINT, [0.0, 0.0, 0.0]),
            FV.H: (FC.POINT, [90.0, 90.0, 90.0]),
        },
        coords={FC.STATE: farm[FC.STATE], FC.POINT: [7, 2, 5]},
    )
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        result = algorithm.calc_outputs(
            outputs=PointCalculator(states_mean=True, weight_turbine=1),
            farm_results=farm,
            point_results=points,
        )
    np.testing.assert_allclose(result[FV.WS], 12.2)
    np.testing.assert_array_equal(result[FC.POINT], [7, 2, 5])
    np.testing.assert_allclose(result.x, [20.0, 0.0, 10.0])


def test_table_fields_transposition_selection_and_auto_evaluation(
    algorithm, monkeypatch
):
    output = StateTurbineTable(
        variables=[FV.EFF, FV.WEIGHT],
        name_map={FV.EFF: "efficiency", FC.STATE: "time"},
        transpose=True,
        isel={"time": [4, 0], FC.TURBINE: [1]},
    )
    original = output.calculate
    payloads = []

    def calculate(*args, **kwargs):
        before = _snapshot(output)
        result = original(*args, **kwargs)
        assert _snapshot(output) == before
        payload = result[output.var("data")]
        assert set(payload["data_vars"]) == {FV.EFF, FV.WEIGHT}
        payloads.append(payload)
        return result

    monkeypatch.setattr(output, "calculate", calculate)
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        result = algorithm.calc_farm(outputs=output)
    assert payloads
    assert result.efficiency.dims == (FC.TURBINE, "time")
    np.testing.assert_array_equal(result.time, [50, 10])
    np.testing.assert_allclose(result.efficiency, 1.0)


@pytest.mark.parametrize("engine", ["default", "numpy", "threads", "process"])
def test_supplied_table_skips_chunks_and_preserves_input(
    algorithm, monkeypatch, tmp_path, engine
):
    farm = xr.Dataset(
        {
            FV.P: ((FC.STATE, FC.TURBINE), np.arange(10).reshape(5, 2) / 1000),
            FV.REWS: (FC.TURBINE, [6.0, 7.0]),
        },
        coords={FC.STATE: [10, 20, 30, 40, 50], FC.TURBINE: [0, 1]},
        attrs={"source": "provided"},
    )
    farm[FV.P].attrs["units"] = "MW"
    original = farm.copy(deep=True)
    output = StateTurbineTable(
        name_map={FV.P: "power", FC.STATE: "time"},
        transpose=True,
        isel={"time": [1, 0]},
        to_file="table.nc",
        out_dir=tmp_path,
    )
    name_map = output.name_map
    process = output.process

    def parent_process(algo, data, results):
        assert output.running and algo.running
        return process(algo, data, results)

    def forbidden(*args, **kwargs):
        pytest.fail("A supplied plain table dispatched farm/chunk calculations")

    monkeypatch.setattr(output, "process", parent_process)
    monkeypatch.setattr(foxes.core.Algorithm, "calc_farm", forbidden)
    monkeypatch.setattr(output, "calculate", forbidden)
    with foxes.Engine.new(engine, n_procs=2, verbosity=0) as backend:
        monkeypatch.setattr(backend, "_run_calculation", forbidden)
        result = algorithm.calc_outputs(
            outputs=output, farm_results=farm, states_sel=[50, 10]
        )
        repeated = algorithm.calc_outputs(
            outputs=output, farm_results=farm, states_sel=[50, 10]
        )
    xr.testing.assert_identical(repeated, result)
    np.testing.assert_array_equal(result.time, [10, 50])
    np.testing.assert_allclose(result.power, np.array([[0, 8], [1, 9]]))
    assert result.power.attrs["units"] == "kW"
    assert result[FV.REWS].dims == (FC.TURBINE,)
    assert result.attrs["source"] == "provided"
    xr.testing.assert_identical(farm, original)
    with xr.open_dataset(tmp_path / "table.nc") as written:
        xr.testing.assert_identical(written, result)
    assert not output.running and not algorithm.running
    assert output.name_map is name_map


class _ParentOnlyTable(StateTurbineTable):
    def calculate(self, *args, **kwargs):
        raise AssertionError("A parent-only table was evaluated on a chunk")


@pytest.mark.parametrize("engine", ["numpy", "process", "dask"])
def test_mixed_supplied_outputs_skip_parent_only_children(algorithm, engine):
    if engine == "dask":
        pytest.importorskip("dask")
    with foxes.Engine.new("single", verbosity=0):
        farm = algorithm.calc_farm()
    table = _ParentOnlyTable(result_name="table")
    with foxes.Engine.new(engine, n_procs=2, chunk_size_states=2, verbosity=0):
        results = algorithm.calc_outputs(
            outputs=[table, "farm_results"],
            farm_results=farm,
            states_sel=[50, 10, 30],
            ret_dict=True,
        )
    np.testing.assert_array_equal(results["table"][FC.STATE], [50, 10, 30])
    xr.testing.assert_allclose(results["table"][FV.P], results["farm_results"][FV.P])
    assert not table.running and not algorithm.running


def test_supplied_table_failure_restores_parent_configuration(algorithm):
    output = StateTurbineTable(variables=[FV.P])
    name_map, write_pars = output.name_map, output.write_pars
    farm = xr.Dataset(coords={FC.STATE: [10, 20, 30, 40, 50], FC.TURBINE: [0, 1]})
    with foxes.Engine.new("numpy", verbosity=0):
        with pytest.raises(KeyError, match="Missing farm fields"):
            algorithm.calc_outputs(outputs=output, farm_results=farm)
    assert output.name_map is name_map and output.write_pars is write_pars
    assert not output.running and not algorithm.running


def test_supplied_table_selects_lazy_rows_before_power_conversion(algorithm):
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")
    reads = []

    @dask.delayed
    def load(index):
        reads.append(index)
        return np.array([[index, index + 10]], dtype=float) / 1000

    power = da.concatenate(
        [da.from_delayed(load(i), shape=(1, 2), dtype=float) for i in range(5)]
    )
    farm = xr.Dataset(
        {FV.P: ((FC.STATE, FC.TURBINE), power, {"units": "MW"})},
        coords={FC.STATE: [10, 20, 30, 40, 50]},
    )
    output = StateTurbineTable(
        variables=[FV.P],
        name_map={FV.P: "power", FC.STATE: "time", FC.TURBINE: "wt"},
        isel={"time": [4, 1], "wt": 1},
        sel={"time": [20]},
    )
    with (
        dask.config.set(scheduler="synchronous"),
        foxes.Engine.new("numpy", verbosity=0),
    ):
        table = algorithm.calc_outputs(outputs=output, farm_results=farm)
    assert reads == [1]
    np.testing.assert_array_equal(table["time"], [20])
    np.testing.assert_array_equal(table["power"], [11])
    assert table["power"].attrs["units"] == "kW"
    assert "wt" not in table.coords


@pytest.mark.parametrize("with_turbine_axis", [False, True])
def test_supplied_table_uses_original_turbine_ids_for_power(with_turbine_axis):
    algo = SimpleNamespace(
        n_turbines=2,
        farm_controller=SimpleNamespace(
            turbine_types=[SimpleNamespace(P_unit="kW"), SimpleNamespace(P_unit="MW")]
        ),
    )
    power = (
        ((FC.STATE, FC.TURBINE), [[200, 1.5]])
        if with_turbine_axis
        else (FC.STATE, [1.5])
    )
    data = xr.Dataset({FV.P: power, FV.WS: ((FC.STATE, FC.TURBINE), [[8, 8]])})
    output = StateTurbineTable(variables=[FV.P, FV.WS], isel={FC.TURBINE: 1})
    pending = output.get_initial_collected_results(algo, farm_data=data)
    if with_turbine_axis:
        result = output.finalize_results(algo, 0, 0, pending)
        np.testing.assert_array_equal(
            result[output.get_result_key("result")][FV.P], [1500]
        )
    else:
        with pytest.raises(
            ValueError, match="needs a turbine axis or declared power unit"
        ):
            output.finalize_results(algo, 0, 0, pending)


@pytest.mark.parametrize("dims", [(FC.STATE, FC.TURBINE), (FC.STATE,), ()])
def test_supplied_table_units_without_explicit_turbine_coordinates(algorithm, dims):
    values = np.full(tuple(5 if d == FC.STATE else 2 for d in dims), 0.002)
    farm = xr.Dataset({FV.P: (dims, values)})
    farm[FV.P].attrs["units"] = "MW"
    output = StateTurbineTable(variables=[FV.P])
    with foxes.Engine.new("numpy", verbosity=0):
        first = algorithm.calc_outputs(outputs=output, farm_results=farm)
        repeated = algorithm.calc_outputs(outputs=output, farm_results=first)
    assert first[FV.P].dims == dims
    np.testing.assert_allclose(first[FV.P], 2.0)
    xr.testing.assert_identical(first, repeated)
    np.testing.assert_allclose(farm[FV.P], 0.002)
    assert farm[FV.P].attrs["units"] == "MW"


@pytest.mark.parametrize(
    "aggregation",
    [
        {"aggregate_states": True},
        {"aggregate_turbines": "all"},
        {"aggregate_turbines": "all", "aggregate_states": True},
    ],
)
def test_supplied_aggregating_table_preserves_chunk_reductions(
    algorithm, monkeypatch, aggregation
):
    output = StateTurbineTable(**aggregation)
    labels = [50, 10, 30]
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        farm = algorithm.calc_farm(finalize=False)
        expected = algorithm.calc_farm(
            outputs=output, sel={FC.STATE: labels}, finalize=False
        )

        def forbidden(*args, **kwargs):
            pytest.fail("Output-only aggregation called Algorithm.calc_farm")

        monkeypatch.setattr(foxes.core.Algorithm, "calc_farm", forbidden)
        result = algorithm.calc_outputs(
            outputs=output, farm_results=farm, states_sel=labels
        )
    xr.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("labels", [[42], pd.date_range("2020", periods=3), ["a", "b"]])
@pytest.mark.parametrize("shading", ["flat", "nearest"])
def test_maps_singletons_and_non_numeric_labels(algorithm, labels, tmp_path, shading):
    values = np.arange(len(labels) * 2).reshape(len(labels), 2)
    data = xr.Dataset(
        {FV.P: ((FC.STATE, FC.TURBINE), values)},
        coords={FC.STATE: labels, FC.TURBINE: [0, 1]},
    )
    # Match the algorithm metadata to the supplied state labels.
    algorithm.states = foxes.input.states.StatesTable(
        pd.DataFrame({FV.WS: np.ones(len(labels))}, index=labels),
        output_vars=[FV.WS, FV.WD, FV.TI, FV.RHO],
        fixed_vars={FV.WD: 270.0, FV.TI: 0.08, FV.RHO: 1.225},
    )
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        ax = algorithm.calc_outputs(
            outputs=StateTurbineMap(
                to_file="map.png", out_dir=tmp_path, plot_pars={"shading": shading}
            ),
            farm_results=data,
        )
    np.testing.assert_array_equal(
        np.asarray(ax.collections[0].get_array()).ravel(), values.T.ravel()
    )
    x, y = np.meshgrid(np.arange(len(labels) + 1), np.arange(3))
    np.testing.assert_array_equal(
        ax.collections[0].get_coordinates(), np.stack([x, y], axis=-1)
    )
    np.testing.assert_array_equal(ax.get_xticks(), np.arange(len(labels)) + 0.5)
    assert [tick.get_text() for tick in ax.get_xticklabels()] == (
        data[FC.STATE].to_numpy().astype(str).tolist()
    )
    assert (tmp_path / "map.png").stat().st_size
    plt.close(ax.figure)


@pytest.mark.parametrize("dimension", [FC.STATE, FC.TURBINE])
def test_gouraud_map_draws_cells_on_a_singleton_axis(algorithm, dimension):
    values = np.arange(10).reshape(5, 2)
    farm = xr.Dataset(
        {FV.P: ((FC.STATE, FC.TURBINE), values)},
        coords={FC.STATE: [10, 20, 30, 40, 50], FC.TURBINE: [0, 1]},
    )
    output = StateTurbineMap(isel={dimension: [1]}, plot_pars={"shading": "gouraud"})
    with foxes.Engine.new("numpy", verbosity=0):
        ax = algorithm.calc_outputs(outputs=output, farm_results=farm)
    try:
        image = ax.collections[0]
        selected = farm.isel({dimension: [1]})[FV.P].to_numpy().T
        x, y = np.meshgrid(
            np.arange(selected.shape[1] + 1), np.arange(selected.shape[0] + 1)
        )
        np.testing.assert_array_equal(
            image.get_coordinates(), np.stack([x, y], axis=-1)
        )
        np.testing.assert_array_equal(
            np.asarray(image.get_array()).ravel(), selected.ravel()
        )
    finally:
        plt.close(ax.figure)


def test_map_labels_original_implicit_turbine_positions(algorithm):
    values = np.arange(10).reshape(5, 2)
    farm = xr.Dataset(
        {FV.P: ((FC.STATE, FC.TURBINE), values)},
        coords={FC.STATE: [10, 20, 30, 40, 50]},
    )
    output = StateTurbineMap(isel={FC.TURBINE: [1]})
    with foxes.Engine.new("numpy", verbosity=0):
        ax = algorithm.calc_outputs(outputs=output, farm_results=farm)
    try:
        assert [tick.get_text() for tick in ax.get_yticklabels()] == ["1"]
        np.testing.assert_array_equal(
            np.asarray(ax.collections[0].get_array()).ravel(), values[:, 1]
        )
    finally:
        plt.close(ax.figure)


def test_metadata_only_rotor_output(algorithm, tmp_path):
    with foxes.Engine.new("numpy", verbosity=0):
        metadata = algorithm.calc_outputs(outputs=RotorPointPlot(plot=False))
        assert metadata.points.shape[-1] == 3
        np.testing.assert_allclose(metadata.weights.sum(), 1)
        figure, first = plt.subplots()
        image = algorithm.calc_outputs(
            outputs=RotorPointPlot(
                plot_pars={"ax": first},
                to_file="rotor.png",
                out_dir=tmp_path,
            )
        )
        assert image.axes is first
        plt.close(figure)
    assert figure.number not in plt.get_fignums()
    assert (tmp_path / "rotor.png").stat().st_size


def test_curves_collect_executing_scan_without_hidden_runs(algorithm, monkeypatch):
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        farm = algorithm.calc_farm(outputs="farm_results_all", finalize=False)

        def forbidden(*args, **kwargs):
            pytest.fail("A curve output launched a hidden farm calculation")

        monkeypatch.setattr(algorithm, "calc_farm", forbidden)
        axes = algorithm.calc_outputs(
            outputs=TurbineTypeCurves(),
            farm_results=farm,
        )
    assert len(axes) == 2
    for ax in axes:
        assert len(ax.lines) == 2
    np.testing.assert_allclose(axes[0].lines[0].get_ydata(), farm[FV.P][:, 0])
    plt.close(axes[0].figure)


@pytest.mark.parametrize(
    "isel,turbines,states",
    [
        ({FC.TURBINE: [1, 0, 1]}, [1, 0, 1], [1, 2, 0, 4, 3]),
        ({FC.TURBINE: 1}, [1], [1, 2, 0, 4, 3]),
        ({FC.STATE: 2}, [0, 1], [2]),
        ({FC.STATE: 2, FC.TURBINE: 1}, [1], [2]),
    ],
)
@pytest.mark.parametrize("explicit_turbines", [True, False])
def test_curves_plot_selected_positions(
    algorithm, isel, turbines, states, explicit_turbines
):
    speeds = np.broadcast_to(np.array([8, 6, 6, 10, 9])[:, None], (5, 2))
    powers = np.arange(10).reshape(5, 2)
    data = xr.Dataset(
        {
            FV.AMB_REWS: ((FC.STATE, FC.TURBINE), speeds),
            FV.P: ((FC.STATE, FC.TURBINE), powers),
        },
        coords={FC.STATE: [10, 20, 30, 40, 50], FC.TURBINE: [0, 1]},
    )
    if not explicit_turbines:
        data = data.drop_vars(FC.TURBINE)
    with foxes.Engine.new("numpy", verbosity=0):
        (ax,) = algorithm.calc_outputs(
            outputs=TurbineTypeCurves(variables=[FV.P], isel=isel),
            farm_results=data,
        )
    try:
        assert len(ax.lines) == len(turbines)
        for line, turbine in zip(ax.lines, turbines):
            np.testing.assert_array_equal(line.get_xdata(), speeds[states, turbine])
            np.testing.assert_array_equal(line.get_ydata(), powers[states, turbine])
            assert line.get_label() == algorithm.farm.turbine_names[turbine]
    finally:
        plt.close(ax.figure)


def test_static_point_calculator_coordinates_release_state_storage(algorithm):
    count = 64
    labels = [10, 20, 30, 40, 50]
    points = xr.Dataset(
        {FV.WS: ((FC.STATE, FC.POINT), np.full((len(labels), count), 8.0))},
        coords={
            FC.STATE: labels,
            FV.X: (FC.POINT, np.arange(count, dtype=float)),
            FV.Y: (FC.POINT, np.zeros(count)),
            FV.H: (FC.POINT, np.full(count, 90.0)),
        },
    )
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=32, verbosity=0
    ):
        result = algorithm.calc_outputs(outputs=PointCalculator(), point_results=points)
    for axis, field in zip("xyz", (FV.X, FV.Y, FV.H)):
        assert result[axis].dims == (FC.POINT,)
        values = result[axis].to_numpy()
        np.testing.assert_array_equal(values, points[field])
        backing = values
        while isinstance(backing.base, np.ndarray):
            backing = backing.base
        assert backing.nbytes == values.nbytes


@pytest.mark.parametrize("with_figure", [False, True])
def test_layout_uses_and_preserves_caller_axes(algorithm, tmp_path, with_figure):
    fig, ax = plt.subplots()
    options = {"ax": ax, "fig": fig} if with_figure else {"ax": ax}
    path = tmp_path / "layout.png"
    layout = FarmLayoutOutput(parameters=options)
    writer = FarmLayoutOutput(
        operation="write_plot",
        parameters={**options, "file_name": path.name},
        out_dir=tmp_path,
    )
    figures = plt.get_fignums()
    try:
        with foxes.Engine.new("numpy", verbosity=0):
            assert algorithm.calc_outputs(outputs=layout) is ax
            algorithm.calc_outputs(outputs=writer)
        assert plt.get_fignums() == figures
        assert path.stat().st_size
        assert len(ax.collections) == 2
    finally:
        plt.close(fig)


def test_yaml_matplotlib_composes_constructor_outputs(algorithm, tmp_path):
    config = Dict(
        outputs=[
            Dict(
                output_type="plt",
                functions=[Dict(function="subplots", result_labels=["$fig", "$ax"])],
            ),
            Dict(
                output_type="RotorPointPlot", with_engine=False, plot_pars={"ax": "$ax"}
            ),
            Dict(
                object="$fig",
                functions=[Dict(function="savefig", fname=tmp_path / "composed.png")],
            ),
            Dict(output_type="plt", functions=[Dict(function="close", args=["$fig"])]),
        ]
    )
    results, storage = run_outputs(config, algorithm, verbosity=0)
    assert results[1][1][0].axes is storage["$ax"]
    assert (tmp_path / "composed.png").stat().st_size
    assert storage["$fig"].number not in plt.get_fignums()
    with pytest.raises(ValueError, match="constructor options"):
        run_outputs(
            Dict(outputs=[Dict(output_type="StateTurbineMap", functions=[])]), algorithm
        )


@pytest.mark.parametrize(
    "factory,options,match",
    [
        (StateTurbineTable, {"variables": []}, "field names"),
        (PointCalculator, {"variables": []}, "field names"),
    ],
)
def test_invalid_constructor_options(factory, options, match):
    with pytest.raises(ValueError, match=match):
        factory(**options)
