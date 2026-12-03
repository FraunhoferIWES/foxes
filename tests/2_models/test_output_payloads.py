"""Worker payloads retain only data required by each output's final contract."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.models.outputs import (
    FarmLayoutOutput,
    FarmResultsCountWriter,
    FarmResultsOutput,
    FarmResultsPeriodWriter,
    FlowPlots2D,
    PointResultsOutput,
    RosePlotOutput,
    WindRoseBinPlot,
)


@pytest.fixture
def farm_data():
    count = 7
    states = pd.date_range("2026-01-01", periods=count, freq="h")
    values = np.arange(count * 2, dtype=float).reshape(count, 2) + 1
    weights = np.array([0.05, 0.1, 0.15, 0.2, 0.05, 0.25, 0.2])
    return xr.Dataset(
        {
            FV.P: ((FC.STATE, FC.TURBINE), values),
            FV.AMB_P: ((FC.STATE, FC.TURBINE), values + 3),
            FV.REWS: ((FC.STATE, FC.TURBINE), values / 3),
            FV.AMB_REWS: ((FC.STATE, FC.TURBINE), values / 3 + 1),
            FV.AMB_WD: ((FC.STATE, FC.TURBINE), np.tile([355.0, 10.0], (count, 1))),
            FV.WEIGHT: ((FC.STATE,), weights),
            FV.CAP: ((FC.TURBINE,), [50.0, 100.0]),
            FV.X: ((FC.STATE, FC.TURBINE), values * 100),
            FV.Y: ((FC.STATE, FC.TURBINE), values * 10),
            FV.H: ((FC.STATE, FC.TURBINE), values + 90),
        },
        coords={FC.STATE: states, FC.TURBINE: [0, 1]},
    )


@pytest.fixture
def algorithm(farm_data):
    states = foxes.input.states.StatesTable(
        pd.DataFrame(
            {FV.WS: np.ones(farm_data.sizes[FC.STATE])},
            index=farm_data[FC.STATE].values,
        ),
        output_vars=[FV.WS, FV.WD, FV.TI, FV.RHO],
        fixed_vars={FV.WD: 270.0, FV.TI: 0.08, FV.RHO: 1.225},
    )
    farm = foxes.WindFarm()
    for i in range(2):
        farm.add_turbine(
            foxes.Turbine(
                [i * 600.0, 0.0], H=90.0, D=100.0, turbine_models=["NREL5MW"]
            ),
            verbosity=0,
        )
    algo = foxes.algorithms.Downwind(farm, states, wake_models=[], verbosity=0)
    algo.initialize()
    return algo


def test_rose_wraps_equivalent_bearings_across_chunks(algorithm, farm_data):
    farm_data[FV.AMB_WD].values[:4, 0] = [0, 360, 720, -90]
    farm_data[FV.WEIGHT].values[:] = [0.25] * 4 + [0.0] * 3
    output = RosePlotOutput(ws_bins=[0, 8], wd_sectors=4, add_inf=False, plot=False)
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        result = algorithm.calc_outputs(outputs=output, farm_results=farm_data)
    np.testing.assert_allclose(result["frequency"].values[:, 0], [75, 0, 0, 25])


def test_frequency_rose_does_not_duplicate_infinite_edge(algorithm, farm_data):
    output = RosePlotOutput(ws_bins=[0, 2, np.inf], add_inf=True, plot=False)
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        data = algorithm.calc_outputs(outputs=output, farm_results=farm_data)
    np.testing.assert_array_equal(data.attrs[f"{FV.AMB_REWS}_bounds"], [0, 2, np.inf])
    assert data.sizes[FV.AMB_REWS] == 2
    assert data.frequency.sum().item() == pytest.approx(100)


@pytest.mark.parametrize("binned", [False, True])
def test_roses_match_configured_sector_count(algorithm, farm_data, binned):
    options = dict(ws_bins=[0, 50], wd_sectors=161, plot=False)
    output = (
        WindRoseBinPlot(variable=FV.P, **options)
        if binned
        else RosePlotOutput(add_inf=False, **options)
    )
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        data = algorithm.calc_outputs(outputs=output, farm_results=farm_data)
    assert data.sizes[FV.AMB_WD] == 161
    edges = data.attrs[f"{FV.AMB_WD}_bounds"]
    assert len(edges) == 162
    np.testing.assert_allclose(data[FV.AMB_WD], (edges[:-1] + edges[1:]) / 2)


@pytest.mark.parametrize("use_points", [False, True])
@pytest.mark.parametrize("contraction", ["mean_no_weights", "sum_no_weights"])
def test_unweighted_rose_does_not_require_weights(
    algorithm, farm_data, use_points, contraction
):
    farm_data = farm_data.drop_vars([FV.WEIGHT, FV.CAP])
    fields = [FV.AMB_REWS, FV.AMB_WD, FV.REWS]
    points = (
        farm_data[fields]
        .rename({FC.TURBINE: FC.POINT})
        .assign_coords(
            {
                FV.X: (FC.POINT, [0.0, 600.0]),
                FV.Y: (FC.POINT, [0.0, 0.0]),
                FV.H: (FC.POINT, [90.0, 90.0]),
            }
        )
    )
    output = WindRoseBinPlot(
        variable=FV.REWS,
        ws_bins=[0, 50],
        wd_sectors=1,
        plot=False,
        contraction=contraction,
        use_points=use_points,
    )
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=1, verbosity=0
    ):
        data = algorithm.calc_outputs(
            outputs=output,
            farm_results=farm_data,
            point_results=points if use_points else None,
        )
    values = farm_data[FV.REWS][:, 0].to_numpy()
    expected = values.mean() if contraction == "mean_no_weights" else values.sum()
    np.testing.assert_allclose(data[FV.REWS], [[expected]])


@pytest.mark.parametrize("variable", [FV.AMB_WD, FV.AMB_REWS])
def test_rose_can_reduce_a_binning_field(algorithm, farm_data, variable):
    import matplotlib.pyplot as plt

    output = WindRoseBinPlot(variable=variable, ws_bins=[0, 50], wd_sectors=1)
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        ax, data = algorithm.calc_outputs(outputs=output, farm_results=farm_data)
    try:
        expected_dims = tuple(
            f"bin_{v}" if v == variable else v for v in (FV.AMB_WD, FV.AMB_REWS)
        )
        assert data[variable].dims == expected_dims
        expected = np.average(farm_data[variable][:, 0], weights=farm_data[FV.WEIGHT])
        np.testing.assert_allclose(data[variable], [[expected]])
        assert data[variable].attrs["units"] == data[f"bin_{variable}"].attrs["units"]
        assert f"bin_{variable}_bounds" in data.attrs
        np.testing.assert_allclose(ax.collections[0].get_array(), expected)
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("contraction", ["weights", "mean_no_weights"])
def test_rose_means_are_circular_across_chunks(algorithm, farm_data, contraction):
    farm_data[FV.AMB_WD].values[:4, 0] = [359, 1, 90, 270]
    farm_data[FV.AMB_REWS].values[:, 0] = [2, 2, 6, 6, 10, 10, 10]
    farm_data[FV.WEIGHT].values[:] = [0.25, 0.25, 0.25, 0.25, 0, 0, 0]
    output = WindRoseBinPlot(
        variable=FV.AMB_WD,
        ws_bins=[0, 4, 8],
        wd_sectors=1,
        contraction=contraction,
        plot=False,
    )
    with foxes.Engine.new("numpy", chunk_size_states=1, verbosity=0):
        result = algorithm.calc_outputs(outputs=output, farm_results=farm_data)
    np.testing.assert_allclose(result[FV.AMB_WD], [[0, np.nan]], atol=1e-12)


def test_weighted_rose_and_layout_ignore_zero_weight_nan(algorithm, farm_data):
    import matplotlib.pyplot as plt

    farm_data[FV.WEIGHT].values[:] = [1, 0, 0, 0, 0, 0, 0]
    farm_data[FV.P].values[1:] = np.nan
    rose = WindRoseBinPlot(variable=FV.P, ws_bins=[0, 50], wd_sectors=1, plot=False)
    layout = FarmLayoutOutput(parameters={"color_by": "mean_P"})
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        result = algorithm.calc_outputs(outputs=[rose, layout], farm_results=farm_data)
    axes = result[layout.get_result_key("result")]
    try:
        np.testing.assert_allclose(result[rose.get_result_key("result")][FV.P], [[1]])
        np.testing.assert_allclose(axes.collections[0].get_array(), [1, 2])
    finally:
        plt.close(axes.figure)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("kind", ["count", "period"])
def test_mean_direction_writer_shares_physical_fields(
    algorithm, farm_data, tmp_path, reverse, kind
):
    farm_data[FV.WD] = farm_data[FV.AMB_WD]
    options = dict(variables=[FV.WD], aggregate_states=True, out_dir=tmp_path)
    writer = (
        FarmResultsCountWriter("direction", 3, **options)
        if kind == "count"
        else FarmResultsPeriodWriter("direction", period="day", **options)
    )
    collector = FarmResultsOutput(variables=[FV.P], aggregate_states=True)
    outputs = [collector, writer] if reverse else [writer, collector]
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        result = algorithm.calc_outputs(outputs=outputs, farm_results=farm_data)
    power = result[FC.MEAN_FARM_RESULTS]
    assert FV.WD not in power
    np.testing.assert_allclose(
        power[FV.P], farm_data[FV.WEIGHT].values @ farm_data[FV.P].values
    )
    files = sorted(tmp_path.glob("direction_*.nc"))
    assert len(files) == (3 if kind == "count" else 1)
    for path in files:
        with xr.open_dataset(path) as written:
            assert FV.P not in written
            np.testing.assert_allclose(written[FV.WD], [355.0, 10.0])


def test_layout_reads_only_requested_dask_blocks(algorithm, farm_data):
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")
    visited = []

    @dask.delayed
    def load(variable, state_i, values):
        visited.append((variable, state_i))
        return values

    variables = {}
    for variable in (FV.X, FV.Y, FV.H, FV.P):
        blocks = [
            da.from_delayed(load(variable, i, row[None]), shape=(1, 2), dtype=float)
            for i, row in enumerate(farm_data[variable].values)
        ]
        variables[variable] = ((FC.STATE, FC.TURBINE), da.concatenate(blocks))
    lazy = xr.Dataset(variables, coords=farm_data.coords)
    output = FarmLayoutOutput(
        operation="get_layout_data", from_results=True, results_state=3
    )
    with (
        dask.config.set(scheduler="synchronous"),
        foxes.Engine.new("numpy", chunk_size_states=1, verbosity=0),
    ):
        result = algorithm.calc_outputs(outputs=output, farm_results=lazy)
    np.testing.assert_array_equal(
        result, np.column_stack([farm_data[v].values[3] for v in (FV.X, FV.Y, FV.H)])
    )
    assert sorted(visited) == sorted(
        (v, i) for v in (FV.X, FV.Y, FV.H) for i in range(farm_data.sizes[FC.STATE])
    )


@pytest.mark.parametrize(
    "contraction", ["frequency", "weights", "mean_no_weights", "sum_no_weights"]
)
@pytest.mark.parametrize("chunk_size", [1, 3, 7])
def test_rose_payloads_contain_bins_not_state_samples(
    algorithm, farm_data, monkeypatch, contraction, chunk_size
):
    parameters = dict(ws_bins=[0, 2, 4, 6, 8], wd_sectors=8, plot=False)
    if contraction == "frequency":
        output = RosePlotOutput(**parameters)
        north = [5.0, 45.0, 50.0, 0.0]
    else:
        output = WindRoseBinPlot(variable=FV.P, contraction=contraction, **parameters)
        north = {
            "weights": [1.0, 2.45 / 0.45, 11.6, np.nan],
            "mean_no_weights": [1.0, 5.0, 11.0, np.nan],
            "sum_no_weights": [1.0, 15.0, 33.0, 0.0],
        }[contraction]
    empty = np.nan if contraction in {"weights", "mean_no_weights"} else 0.0
    expected = np.full((8, 4), empty)
    expected[0] = north
    calculate = type(output).calculate
    inspected = []

    def capture(self, *args, **kwargs):
        result = calculate(self, *args, **kwargs)
        payload = result[self.var("data")]
        assert set(payload) <= {"sum", "weight"}
        assert all(values.shape == (8, 4) for values in payload.values())
        assert sum(values.nbytes for values in payload.values()) <= 2 * 8 * 4 * 8
        inspected.append(payload)
        return result

    monkeypatch.setattr(type(output), "calculate", capture)
    with foxes.Engine.new("numpy", chunk_size_states=chunk_size, verbosity=0):
        result = algorithm.calc_outputs(outputs=output, farm_results=farm_data)
    assert inspected
    variable = "frequency" if contraction == "frequency" else FV.P
    np.testing.assert_allclose(result[variable], expected)
    assert result[variable].dims == (FV.AMB_WD, FV.AMB_REWS)
    np.testing.assert_array_equal(result[FV.AMB_WD], np.arange(0, 360, 45))
    np.testing.assert_array_equal(result[FV.AMB_REWS], [1, 3, 5, 7])
    np.testing.assert_array_equal(
        result.attrs[f"{FV.AMB_WD}_bounds"], np.arange(-22.5, 360, 45)
    )
    np.testing.assert_array_equal(
        result.attrs[f"{FV.AMB_REWS}_bounds"], [0, 2, 4, 6, 8]
    )


@pytest.mark.parametrize("position", [0, 4, -1, -5])
def test_layout_payload_returns_only_selected_geometry(
    algorithm, farm_data, monkeypatch, position
):
    output = FarmLayoutOutput(
        operation="get_layout_data", from_results=True, results_state=position
    )
    calculate = FarmLayoutOutput.calculate
    inspected = []

    def capture(self, *args, **kwargs):
        result = calculate(self, *args, **kwargs)
        payload = result[self.var("data")]
        assert "data_vars" not in payload
        for geometry in payload["geometry"].values():
            assert set(geometry) == {FV.X, FV.Y, FV.H}
            assert all(values.shape == (2,) for values in geometry.values())
        inspected.append(payload)
        return result

    monkeypatch.setattr(FarmLayoutOutput, "calculate", capture)
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        result = algorithm.calc_outputs(outputs=output, farm_results=farm_data)
    expected = np.stack(
        [farm_data[v].values[position] for v in (FV.X, FV.Y, FV.H)], axis=-1
    )
    np.testing.assert_allclose(result, expected)
    assert inspected


def test_algorithm_layout_output_sends_no_scientific_arrays(algorithm, monkeypatch):
    output = FarmLayoutOutput(operation="get_layout_data")
    calculate = FarmLayoutOutput.calculate
    inspected = []

    def capture(self, *args, **kwargs):
        result = calculate(self, *args, **kwargs)
        assert self.var("data") not in result
        inspected.append(True)
        return result

    monkeypatch.setattr(FarmLayoutOutput, "calculate", capture)
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        result = algorithm.calc_farm(outputs=output)
    assert result.shape == (2, 3)
    assert inspected


@pytest.mark.parametrize(
    "point, labels",
    [
        (0, np.arange(7)),
        (3, np.arange(7)),
        (6, np.arange(7)),
        (-1, np.arange(7)),
        (-3, np.arange(7)),
        (-7, np.arange(7)),
        (0, [1, 0, 2, 3, 4, 5, 6]),
        (3, [10, 20, 30, 40, 50, 60, 70]),
        (-3, ["a", "b", "c", "d", "e", "f", "g"]),
    ],
)
def test_rose_selects_one_precomputed_point_across_tiles(
    algorithm, farm_data, point, labels, monkeypatch
):
    count = farm_data.sizes[FC.STATE]
    values = np.arange(count * 7).reshape(count, 7) % 12 + 1.0
    data = xr.Dataset(
        {
            FV.AMB_WS: ((FC.STATE, FC.POINT), values),
            FV.AMB_WD: ((FC.STATE, FC.POINT), values * 27),
            FV.WEIGHT: farm_data[FV.WEIGHT],
        },
        coords={
            FC.STATE: farm_data[FC.STATE],
            FC.POINT: labels,
            FV.X: (FC.POINT, np.arange(7) * 100.0),
            FV.Y: (FC.POINT, np.zeros(7)),
            FV.H: (FC.POINT, np.full(7, 90.0)),
        },
    )
    output = RosePlotOutput(use_points=True, point=point, ws_var=FV.AMB_WS, plot=False)
    calculate = RosePlotOutput.calculate
    inspected = []

    def capture(self, *args, **kwargs):
        result = calculate(self, *args, **kwargs)
        assert set(result) <= {self.var("data")}
        if result:
            inspected.append(result[self.var("data")]["sum"].shape)
        return result

    monkeypatch.setattr(RosePlotOutput, "calculate", capture)
    expected = (
        100
        * np.histogram2d(
            values[:, point] * 27,
            values[:, point],
            bins=[np.arange(-15, 360, 30), output.ws_bins],
            weights=farm_data[FV.WEIGHT].values,
        )[0]
    )
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=3, verbosity=0
    ):
        actual = algorithm.calc_outputs(
            outputs=output, farm_results=farm_data.drop_vars(FV.CAP), point_results=data
        )
    np.testing.assert_allclose(actual.frequency, expected)
    assert actual.frequency.dims == (FV.AMB_WD, FV.AMB_WS)
    assert inspected == [expected.shape] * 4
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=3, verbosity=0
    ):
        composed = algorithm.calc_outputs(
            outputs=[output, PointResultsOutput(variables=[FV.AMB_WS])],
            farm_results=farm_data.drop_vars(FV.CAP),
            point_results=data,
        )
    np.testing.assert_allclose(composed[FC.POINT_RESULTS][FV.AMB_WS], values)
    xr.testing.assert_identical(composed[output.get_result_key("result")], actual)


def test_binned_means_apply_small_weight_threshold_after_global_merge(
    algorithm, farm_data
):
    data = farm_data.copy(deep=True)
    data[FV.WEIGHT].values[:] = 6e-14
    output = WindRoseBinPlot(variable=FV.P, ws_bins=[0, 50], wd_sectors=1, plot=False)
    with foxes.Engine.new("numpy", chunk_size_states=1, verbosity=0):
        actual = algorithm.calc_outputs(outputs=output, farm_results=data)
    np.testing.assert_allclose(actual[FV.P], [[7.0]])
    assert np.isfinite(actual[FV.P]).all()


@pytest.mark.parametrize("color", ["mean_P", "sum_P", "min_P", "max_P", FV.CAP])
def test_layout_color_reductions_preserve_global_values(algorithm, farm_data, color):
    import matplotlib.pyplot as plt

    output = FarmLayoutOutput(parameters={"color_by": color})
    values = farm_data[FV.P].values
    if color == FV.CAP:
        expected = farm_data[FV.CAP]
    elif color.startswith("mean_"):
        expected = np.sum(values * farm_data[FV.WEIGHT].values[:, None], axis=0)
    else:
        expected = getattr(np, color.split("_")[0])(values, axis=0)
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        axes = algorithm.calc_outputs(outputs=output, farm_results=farm_data)
    try:
        np.testing.assert_allclose(axes.collections[0].get_array(), expected)
    finally:
        plt.close(axes.figure)


@pytest.mark.parametrize(
    "category,attribute", [(FC.FARM, "wind_farm_name"), (FC.CLUSTER, "cluster_name")]
)
@pytest.mark.parametrize("radii", [False, True])
def test_layout_colors_named_and_unassigned_memberships(
    algorithm, category, attribute, radii
):
    import matplotlib.pyplot as plt

    setattr(algorithm.farm.turbines[0], attribute, "North bank")
    output = FarmLayoutOutput(
        parameters={"color_by": category, "true_turbine_radii": radii}
    )
    with foxes.Engine.new("numpy", verbosity=0):
        ax = algorithm.calc_outputs(outputs=output)
    try:
        assert [item.get_text() for item in ax.get_legend().get_texts()] == [
            "North bank",
            "<unassigned>",
        ]
        assert len(ax.figure.axes) == 1
        assert not np.array_equal(
            ax.collections[0].get_facecolors(), ax.collections[1].get_facecolors()
        )
    finally:
        plt.close(ax.figure)


def test_layout_requests_fresh_efficiency_but_static_layout_skips_science(
    algorithm, monkeypatch
):
    import matplotlib.pyplot as plt

    with foxes.Engine.new("numpy", verbosity=0):
        farm_results = algorithm.calc_farm(
            outputs=FarmResultsOutput(variables=[FV.EFF, FV.WEIGHT])
        )
        efficiency = (farm_results[FV.EFF] * farm_results[FV.WEIGHT]).sum(FC.STATE)
        axes = algorithm.calc_outputs(
            outputs=FarmLayoutOutput(parameters={"color_by": "mean_EFF"})
        )
        try:
            np.testing.assert_allclose(axes.collections[0].get_array(), efficiency)
        finally:
            plt.close(axes.figure)
        monkeypatch.setattr(
            algorithm, "calc_farm", lambda *a, **k: pytest.fail("Unexpected farm run")
        )
        positions = algorithm.calc_outputs(
            outputs=FarmLayoutOutput(operation="get_layout_data")
        )
    np.testing.assert_allclose(positions[:, 0], [0, 600])


def test_layout_preserves_precomputed_color_field_precedence(algorithm, farm_data):
    import matplotlib.pyplot as plt

    data = farm_data.drop_vars(FV.P)
    data["mean_P"] = ((FC.TURBINE,), [12.0, 34.0])
    output = FarmLayoutOutput(parameters={"color_by": "mean_P"})
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        axes = algorithm.calc_outputs(outputs=output, farm_results=data)
    try:
        np.testing.assert_array_equal(axes.collections[0].get_array(), [12.0, 34.0])
    finally:
        plt.close(axes.figure)


def test_result_layout_uses_selected_diameters_in_tables_and_plots(
    algorithm, farm_data
):
    import matplotlib.pyplot as plt

    diameters = np.arange(farm_data[FV.X].size).reshape(farm_data[FV.X].shape) + 10
    farm_data[FV.D] = (farm_data[FV.X].dims, diameters)
    options = dict(from_results=True, results_state=-2)
    figure = FarmLayoutOutput(parameters={"true_turbine_radii": True}, **options)
    table = FarmLayoutOutput(operation="get_dataframe", **options)
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        layout = algorithm.calc_outputs(outputs=table, farm_results=farm_data)
        axes = algorithm.calc_outputs(outputs=figure, farm_results=farm_data)
    try:
        np.testing.assert_array_equal(layout["D"], diameters[-2])
        widths = [
            np.ptp(path.vertices[:, 0]) for path in axes.collections[0].get_paths()
        ]
        np.testing.assert_allclose(widths, diameters[-2])
    finally:
        plt.close(axes.figure)


@pytest.mark.parametrize("lonlat", [False, True])
def test_layout_boundary_and_rotors_use_plot_units(algorithm, monkeypatch, lonlat):
    import matplotlib.pyplot as plt
    from foxes.utils.geom2d import Circle

    farm = algorithm.farm
    farm.boundary = Circle([250.0, 0.0], 350.0)
    if lonlat:
        monkeypatch.setattr(foxes.WindFarm, "has_lonlat", lambda self: True)
        monkeypatch.setattr(
            foxes.WindFarm,
            "lonlat",
            property(lambda self: np.array([[8, 53], [8.01, 53]])),
        )
    fig, ax = plt.subplots()
    output = FarmLayoutOutput(
        D=100,
        parameters=dict(
            normalize_D=True,
            lonlat=lonlat,
            true_turbine_radii=not lonlat,
            fig=fig,
            ax=ax,
            bargs={"show_boundary": True, "pars_distance": {"N": 30}},
        ),
    )
    with foxes.Engine.new("numpy", verbosity=0):
        axes = algorithm.calc_outputs(outputs=output)
    try:
        assert axes is ax
        axes.figure.canvas.draw()
        if lonlat:
            assert not axes.patches
            assert axes.get_xlim()[1] < 9
            assert axes.get_xlabel() == "Longitude [deg]"
        else:
            (boundary,) = axes.patches
            extent = boundary.get_path().get_extents(
                boundary.get_transform() - axes.transData
            )
            np.testing.assert_allclose(extent.extents, [-1.0, -3.5, 6.0, 3.5])
            fill = axes.collections[-1]
            grid = fill.get_coordinates().reshape(-1, 2)
            actual = (fill.get_transform() - axes.transData).transform(grid)
            np.testing.assert_allclose(actual, grid / 100)
            origin, right, up = axes.transData.transform([[0, 0], [1, 0], [0, 1]])
            assert right[0] - origin[0] == pytest.approx(up[1] - origin[1])
    finally:
        plt.close(axes.figure)


@pytest.mark.parametrize("sectors", [1, 2, 4])
def test_binned_rose_draws_coarse_sectors_and_open_bin(sectors):
    import matplotlib.pyplot as plt
    from foxes.models.outputs._rose import _bins_get_figure

    edges = np.linspace(-180 / sectors, 360 - 180 / sectors, sectors + 1)
    values = np.arange(2 * sectors).reshape(sectors, 2)
    data = xr.Dataset(
        {FV.P: ((FV.AMB_WD, FV.AMB_REWS), values)},
        attrs={
            f"{FV.AMB_WD}_bounds": edges,
            f"{FV.AMB_REWS}_bounds": [0.0, 6.0, np.inf],
        },
    )
    ax = _bins_get_figure(data, WindRoseBinPlot(ws_bins=[0, 6], variable=FV.P), FV.P)
    try:
        ax.figure.canvas.draw()
        mesh = ax.collections[0]
        theta = mesh.get_coordinates()[:, 0, 0]
        np.testing.assert_allclose(theta[0] - theta[-1], 2 * np.pi)
        assert np.max(np.abs(np.diff(theta))) <= np.deg2rad(5) + 1e-14
        assert ax.get_yticklabels()[-1].get_text() == "∞"
        assert np.isinf(data.attrs[f"{FV.AMB_REWS}_bounds"][-1])
        np.testing.assert_array_equal(
            mesh.get_array()[:: (len(theta) - 1) // sectors], values
        )
    finally:
        plt.close(ax.figure)


def test_layout_selection_is_relative_to_selected_states(algorithm, farm_data):
    output = FarmLayoutOutput(
        operation="get_layout_data", from_results=True, results_state=-2
    )
    with foxes.Engine.new("numpy", chunk_size_states=1, verbosity=0):
        result = algorithm.calc_outputs(
            outputs=output,
            farm_results=farm_data,
            states_sel=farm_data[FC.STATE].values[[1, 3, 5]],
        )
    np.testing.assert_allclose(result[:, 0], farm_data[FV.X].values[3])


@pytest.mark.parametrize("position", [7, -8])
def test_layout_reports_unavailable_result_state(algorithm, farm_data, position):
    output = FarmLayoutOutput(
        operation="get_layout_data", from_results=True, results_state=position
    )
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        with pytest.raises(IndexError, match="unavailable"):
            algorithm.calc_outputs(outputs=output, farm_results=farm_data)


@pytest.mark.parametrize("moving", [False, True])
def test_point_collector_transports_static_coordinates_once(
    algorithm, farm_data, monkeypatch, moving
):
    states = farm_data[FC.STATE]
    shape = (len(states), 3)
    x = np.broadcast_to(np.arange(3) * 100.0, shape).copy()
    if moving:
        x += np.arange(len(states))[:, None]
    data = xr.Dataset(
        {FV.WS: ((FC.STATE, FC.POINT), np.arange(np.prod(shape)).reshape(shape) + 1.0)},
        coords={
            FC.STATE: states,
            FC.POINT: [0, 1, 2],
            FV.X: ((FC.STATE, FC.POINT), x),
            FV.Y: (FC.POINT, np.zeros(3)),
            FV.H: (FC.POINT, np.full(3, 90.0)),
        },
    )
    output = PointResultsOutput(variables=[FV.WS])
    calculate = PointResultsOutput.calculate
    inspected = []

    def capture(self, *args, **kwargs):
        result = calculate(self, *args, **kwargs)
        payload = result[FC.POINT_RESULTS]
        assert payload["points"].shape[0] == (len(payload["states"]) if moving else 1)
        inspected.append(True)
        return result

    monkeypatch.setattr(PointResultsOutput, "calculate", capture)
    with foxes.Engine.new(
        "numpy", chunk_size_states=3, chunk_size_points=2, verbosity=0
    ):
        result = algorithm.calc_outputs(
            outputs=output, farm_results=farm_data.drop_vars(FV.CAP), point_results=data
        )
    assert inspected
    np.testing.assert_array_equal(result[FV.WS], data[FV.WS])
    np.testing.assert_array_equal(result[FV.X], x)


@pytest.mark.parametrize("backend", ["numpy", "threads", "process"])
def test_composed_compact_outputs_are_backend_independent(
    algorithm, farm_data, backend
):
    outputs = [
        RosePlotOutput(plot=False, result_name="rose"),
        FarmLayoutOutput(
            operation="get_layout_data",
            from_results=True,
            results_state=-1,
            result_name="layout",
        ),
    ]
    with foxes.Engine.new(backend, n_procs=2, chunk_size_states=2, verbosity=0):
        result = algorithm.calc_outputs(outputs=outputs, farm_results=farm_data)
    assert float(result["rose"]["frequency"].sum()) == pytest.approx(100.0)
    np.testing.assert_allclose(result["layout"][:, 0], farm_data[FV.X].values[-1])


@pytest.mark.parametrize(
    "parameters",
    [
        {"ws_bins": [0]},
        {"ws_bins": [0, 5, 5]},
        {"ws_bins": [0, np.nan, 10]},
        {"wd_sectors": 0},
        {"wd_sectors": 1.5},
    ],
)
def test_rose_rejects_invalid_histogram_configuration(algorithm, parameters):
    output = RosePlotOutput(plot=False, **parameters)
    with pytest.raises(ValueError, match="sectors and increasing bins"):
        output.initialize(algorithm)


@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
@pytest.mark.parametrize("quiver", [False, True])
def test_flow_plot_collects_vectors_and_geometry_only_when_used(
    algorithm, monkeypatch, plane, quiver
):
    import matplotlib.pyplot as plt
    from foxes.models.outputs import SliceData

    output = FlowPlots2D(
        var=FV.TI,
        plane=plane,
        grid_pars={"n_img_points": (2, 3)},
        plot_pars={"quiver_n": 1} if quiver else {},
    )
    calculate = SliceData.calculate
    inspected = []

    def capture(self, *args, **kwargs):
        result = calculate(self, *args, **kwargs)
        payload = self._slice_chunk(result[self._results_key])
        assert not payload["farm"]
        assert set(payload["values"]) == ({FV.TI, FV.WD, FV.WS} if quiver else {FV.TI})
        assert all(value.shape[0] == 1 for value in payload["values"].values())
        inspected.append(True)
        return result

    monkeypatch.setattr(FlowPlots2D, "calculate", capture)
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        figure = algorithm.calc_farm(outputs=output)
    try:
        assert inspected
        assert len(figure.axes[0].collections) >= (2 if quiver else 1)
    finally:
        plt.close(figure)


@pytest.mark.parametrize("plane", ["xz", "yz"])
@pytest.mark.parametrize("x_direction", [0.0, 32.5])
def test_vertical_flow_rotors_and_quiver_share_slice_frame(plane, x_direction):
    import matplotlib.pyplot as plt
    from matplotlib.quiver import Quiver
    from foxes.models.outputs._flow_figures import _gen_states_fig

    angle = np.deg2rad(x_direction)
    basis = np.array(
        [[-np.sin(angle), -np.cos(angle)], [np.cos(angle), -np.sin(angle)]]
    )
    normal = 3.123456789044
    wind_direction = x_direction if plane == "xz" else (x_direction - 90) % 360
    local = np.array([[5.0, normal], [5.0, normal + 0.1]])
    grid = (np.array([0.0, 10.0]), round(normal, 10), np.array([40.0, 60.0]), None)
    if plane == "yz":
        local = local[:, ::-1]
        grid = (grid[1], grid[0], grid[2], grid[3])
    points = local @ basis
    fields = np.empty((1, 2, 2, 2))
    fields[..., 0] = 5.0
    fields[..., 1] = wind_direction
    farm = {
        FV.X: points[None, :, 0],
        FV.Y: points[None, :, 1],
        FV.H: np.full((1, 2), 50.0),
        FV.D: np.full((1, 2), 10.0),
        FV.YAW: np.full((1, 2), wind_direction),
        FV.AMB_WD: np.full((1, 2), wind_direction),
    }
    pars = dict(
        data_format="numpy",
        var=FV.WS,
        variables=[FV.WS, FV.WD],
        x_direction=x_direction,
        vmin=None,
        vmax=None,
    )
    fig, artists = next(
        _gen_states_fig(
            farm,
            FlowPlots2D(),
            (pars, fields, [0], grid),
            plane,
            None,
            True,
            1,
            None,
            False,
            "black",
            {"ret_im": True},
        )
    )
    try:
        quiver = next(artist for artist in artists if isinstance(artist, Quiver))
        np.testing.assert_allclose(quiver.U, 5.0)
        np.testing.assert_array_equal(quiver.V, 0.0)
        (rotor,) = fig.axes[0].lines
        np.testing.assert_allclose(rotor.get_xdata(), [5.0, 5.0])
        np.testing.assert_allclose(rotor.get_ydata(), [45.0, 55.0])
    finally:
        plt.close(fig)
