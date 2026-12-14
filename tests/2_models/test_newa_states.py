from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.interpolate import griddata

import foxes
import foxes.constants as FC
import foxes.input.states.dataset_states as dataset_states_module
import foxes.input.states.newa_states as newa_states_module
import foxes.variables as FV
from foxes.core import MData
from foxes.input.states import NEWAStates
from foxes.input.states.dataset_states import DatasetStates
from foxes.utils import from_lonlat


@pytest.fixture
def newa_farm_input(tmp_path, monkeypatch):
    """Write heterogeneous hub inflow with reversing turbine order."""
    monkeypatch.setattr(foxes.config, "_Config__utmn", 32)
    monkeypatch.setattr(foxes.config, "_Config__utml", "U")
    dims = ("time", "height", "south_north", "west_east")
    shape = (4, 3, 2, 2)
    data = xr.Dataset(
        {
            "WS": (
                dims,
                np.full(shape, 8.0) + np.arange(4)[:, None, None, None] + [0.0, 4.0],
            ),
            "WD": (
                dims,
                np.broadcast_to(
                    np.array([270.0, 90.0, 90.0, 270.0])[:, None, None, None], shape
                ),
            ),
            "XLAT": (dims[2:], [[53.0, 53.0], [53.01, 53.01]]),
            "XLON": (dims[2:], [[8.0, 8.02], [8.0, 8.02]]),
        },
        coords={
            "time": pd.date_range("2025-01-01", periods=4, freq="h"),
            "height": [20.0, 90.0, 180.0],
        },
    )
    path = tmp_path / "newa.nc"
    data.to_netcdf(path, engine=foxes.config.nc_engine)

    xy = from_lonlat(np.array([[8.005, 53.005], [8.015, 53.005]]))
    farm = foxes.WindFarm()
    for point in xy:
        farm.add_turbine(foxes.Turbine(point, turbine_models=["NREL5MW"]), verbosity=0)
    return farm, path, xy


def _newa_farm_results(
    farm, path, rotor="centre", rpoints=None, load_mode="fly", mbook=None
):
    states = NEWAStates(
        path,
        output_vars=[FV.WS, FV.WD],
        fixed_vars={FV.TI: 0.08, FV.RHO: 1.225},
        bounds_extra_space=None,
        load_mode=load_mode,
    )
    algo = foxes.algorithms.Downwind(
        farm,
        states,
        rotor_model=rotor,
        wake_models=["Bastankhah2014_linear_k004"],
        mbook=mbook,
        verbosity=0,
    )
    params = {} if rpoints is None else {algo.rotor_model.name: {"rpoints": rpoints}}
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        return algo.calc_farm(outputs="farm_results_all", calc_parameters=params)


@pytest.mark.parametrize(
    "rotor, yawed", [("centre", False), ("grid9", False), ("grid9", True)]
)
def test_newa_reuses_wind_input_with_reversing_order(
    newa_farm_input, monkeypatch, rotor, yawed
):
    farm, path, _ = newa_farm_input
    mbook = foxes.ModelBook()
    if yawed:
        aligned = _newa_farm_results(farm, path, rotor=rotor, load_mode="preload")
        set_yaw = foxes.models.turbine_models.SetFarmVars()
        set_yaw.add_var(FV.YAW, aligned[FV.AMB_WD].to_numpy() + 30.0)
        mbook.turbine_models["set_yaw"] = set_yaw
        for turbine in farm.turbines:
            turbine.insert_model(0, "set_yaw")
    reference = _newa_farm_results(
        farm, path, rotor=rotor, load_mode="preload", mbook=mbook
    )
    read_nc_file = Mock(wraps=dataset_states_module._read_nc_file)
    monkeypatch.setattr(dataset_states_module, "_read_nc_file", read_nc_file)
    result = _newa_farm_results(farm, path, rotor=rotor, mbook=mbook)

    reads = [
        call
        for call in read_nc_file.call_args_list
        if call.kwargs["mode"] == "load" and call.kwargs["vars"] is not None
    ]
    assert len(reads) == 2
    np.testing.assert_array_equal(result[FV.ORDER], [[0, 1], [1, 0], [1, 0], [0, 1]])
    assert np.all(result[FV.AMB_REWS].diff(FC.TURBINE) > 1)
    if yawed:
        np.testing.assert_allclose(result[FV.YAW], aligned[FV.AMB_WD] + 30.0)
        assert np.all(result[FV.AMB_REWS] < aligned[FV.AMB_REWS])
    xr.testing.assert_allclose(result, reference)


def test_newa_centre_rotor_resamples_explicit_points(newa_farm_input):
    farm, path, xy = newa_farm_input
    reference = _newa_farm_results(farm, path)
    points = np.broadcast_to([*xy[1], 90.0], (2, 2, 1, 3))
    result = _newa_farm_results(farm, path, rpoints=points)

    np.testing.assert_allclose(result[FV.AMB_REWS][:, 0], reference[FV.AMB_REWS][:, 1])
    np.testing.assert_allclose(result[FV.AMB_REWS][:, 1], reference[FV.AMB_REWS][:, 1])


def test_newa_fixed_ti_does_not_read_tke(newa_farm_input):
    farm, path, _ = newa_farm_input
    with xr.open_dataset(path, engine=foxes.config.nc_engine) as source:
        data = source.load()
    data["TKE"] = xr.full_like(data["WS"], np.nan)
    data["RHO"] = xr.full_like(data["WS"], 1.2)
    data.to_netcdf(path, engine=foxes.config.nc_engine)

    states = NEWAStates(path, fixed_vars={FV.TI: 0.06}, bounds_extra_space=None)
    algo = foxes.algorithms.Downwind(farm, states, wake_models=[], verbosity=0)
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        result = algo.calc_farm()

    np.testing.assert_allclose(result[FV.AMB_TI], 0.06)
    np.testing.assert_allclose(result[FV.AMB_RHO], 1.2)


def _interpolation_data():
    grid_points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    values = np.array([[0.0], [1.0], [1.0]])
    return grid_points, values


@pytest.mark.parametrize("plot_pars", [None, {}])
def test_newa_wrf_point_plot_pars_defaults(plot_pars):
    states = NEWAStates("unused.nc", wrf_point_plot_pars=plot_pars)

    assert states.wrf_point_plot_pars == {
        "color": "blue",
        "alpha": 0.2,
        "marker": ".",
        "linestyle": "None",
    }


def test_newa_wrf_point_plot_pars_override_defaults_without_mutating_input():
    plot_pars = {"c": "darkblue", "alpha": 1.0}

    states = NEWAStates("unused.nc", wrf_point_plot_pars=plot_pars)

    assert states.wrf_point_plot_pars == {
        "color": "darkblue",
        "alpha": 1.0,
        "marker": ".",
        "linestyle": "None",
    }
    assert plot_pars == {"c": "darkblue", "alpha": 1.0}


@pytest.mark.parametrize("farm_pars", [None, {"title": "", "alpha": 0, "annotate": 0}])
def test_newa_forwards_wrf_point_plot_pars(monkeypatch, tmp_path, farm_pars):
    plot_file = tmp_path / "wrf_points.png"
    states = NEWAStates(
        "unused.nc",
        wrf_point_plot=plot_file,
        wrf_point_plot_pars={"color": "darkblue", "alpha": 1.0},
        wrf_point_plot_farm_pars=farm_pars,
    )
    states._heights = [100.0]
    data = {
        "XLON": SimpleNamespace(values=np.array([[0.0, 1.0], [0.0, 1.0]])),
        "XLAT": SimpleNamespace(values=np.array([[0.0, 0.0], [1.0, 1.0]])),
    }
    algo = SimpleNamespace(farm=SimpleNamespace(wind_farm_names=["farm"]))
    fig = Mock()
    ax = Mock()
    legend_handles = [Mock(), Mock()]
    ax.get_legend_handles_labels.return_value = (
        legend_handles,
        ["WRF grid points", "farm turbines"],
    )
    monkeypatch.setattr(DatasetStates, "preproc_first", Mock())
    monkeypatch.setattr(newa_states_module, "from_lonlat", lambda values: values)
    monkeypatch.setattr(
        newa_states_module.plt, "subplots", Mock(return_value=(fig, ax))
    )
    monkeypatch.setattr(newa_states_module.plt, "close", Mock())
    monkeypatch.setattr(newa_states_module, "FarmLayoutOutput", Mock())
    layout_figure = Mock()
    monkeypatch.setattr(newa_states_module, "_get_figure", layout_figure)

    states.preproc_first(algo, data)

    assert ax.plot.call_args.kwargs == {
        "color": "darkblue",
        "alpha": 1.0,
        "marker": ".",
        "linestyle": "None",
    }
    layout_pars = {"fig": fig, "ax": ax, "annotate": 0, "fontsize": 12}
    layout_pars.update(farm_pars or {})
    newa_states_module.FarmLayoutOutput.assert_called_once_with()
    assert layout_figure.call_args.args == (
        algo.farm,
        None,
        None,
        newa_states_module.FarmLayoutOutput.return_value,
    )
    assert layout_figure.call_args.kwargs == layout_pars
    ax.legend.assert_called_once_with(
        legend_handles,
        ["WRF grid points", "farm turbines"],
        loc="best",
    )
    fig.savefig.assert_called_once_with(plot_file, bbox_inches="tight")


def test_newa_wrf_point_plot_farm_pars_are_copied_and_validated():
    overrides = {"title": "", "alpha": 0, "annotate": 0}
    states = NEWAStates("unused.nc", wrf_point_plot_farm_pars=overrides)
    assert states.wrf_point_plot_farm_pars == overrides
    assert states.wrf_point_plot_farm_pars is not overrides
    assert NEWAStates("unused.nc").wrf_point_plot_farm_pars == {}
    with pytest.raises(
        TypeError, match="wrf_point_plot_farm_pars must be a dictionary"
    ):
        NEWAStates("unused.nc", wrf_point_plot_farm_pars=[])


def test_newa_wrf_point_plot_pars_rejects_non_dictionary():
    with pytest.raises(TypeError, match="wrf_point_plot_pars must be a dictionary"):
        NEWAStates("unused.nc", wrf_point_plot_pars=[])  # type: ignore[arg-type]


def test_newa_interpolates_spatial_data_without_state_labels():
    states = NEWAStates("unused.nc", output_vars=[FV.WS])
    grid_points, values = _interpolation_data()

    result = states.interpolate_data(
        MData(),
        [FV.X, FV.Y],
        values,
        np.array([[0.25, 0.25]]),
        [FV.WS],
        state_labels=None,
        gpts=grid_points,
    )

    np.testing.assert_allclose(result, [[0.5]])


@pytest.mark.parametrize("rescale", [True, False])
def test_newa_reuses_only_matching_full_grid_geometry(monkeypatch, rescale):
    states = NEWAStates(
        "unused.nc",
        output_vars=[FV.WS],
        check_input_nans=False,
        interp_pars={"rescale": rescale, "fill_value": -99.0},
    )
    expect_reuse = newa_states_module._can_reuse_triangulation()
    triangulate = Mock(wraps=newa_states_module.Delaunay)
    monkeypatch.setattr(newa_states_module, "Delaunay", triangulate)
    mdata = MData()
    points = np.array([[0.0, 0.0], [300.0, 0.0], [0.0, 1.0], [280.0, 1.0]])
    values = np.arange(8.0).reshape(4, 2, 1)

    def check(data, query):
        query = np.asarray(query)
        actual = states.interpolate_data(
            mdata,
            [FV.X, FV.Y],
            data,
            query,
            [FV.WS],
            gpts=points,
        )
        expected = np.stack(
            [
                griddata(
                    points[valid],
                    field[valid],
                    query,
                    rescale=rescale,
                    fill_value=-99.0,
                )
                for field in data[:, :, 0].T
                for valid in [np.isfinite(field)]
            ],
            axis=1,
        )[..., None]
        np.testing.assert_array_equal(actual, expected)

    check(values, [[110.0, 0.4]])
    changed = values + 3.0
    changed[1, 0] = np.nan
    check(changed, [[120.0, 0.7], [500.0, 0.7]])
    assert triangulate.call_count == int(expect_reuse)
    points[-1, 0] -= 20.0
    check(values, [[140.0, 0.6]])
    assert triangulate.call_count == 2 * int(expect_reuse)


def test_newa_reports_spatial_interpolation_error_without_state_labels():
    states = NEWAStates("unused.nc", output_vars=[FV.WS])
    grid_points, values = _interpolation_data()

    with pytest.raises(ValueError, match="outside of bounds"):
        states.interpolate_data(
            MData(),
            [FV.X, FV.Y],
            values,
            np.array([[2.0, 2.0]]),
            [FV.WS],
            state_labels=None,
            gpts=grid_points,
        )


def test_newa_reports_state_data_error_without_state_labels():
    states = NEWAStates("unused.nc", output_vars=[FV.WS])
    grid_points, values = _interpolation_data()
    state_values = np.repeat(values[:, None, :], 2, axis=1)

    with pytest.raises(ValueError, match="outside of bounds"):
        states.interpolate_data(
            MData(),
            [FV.X, FV.Y],
            state_values,
            np.array([[2.0, 2.0]]),
            [FV.WS],
            state_labels=None,
            gpts=grid_points,
        )


def test_newa_interpolates_states_with_independent_valid_points():
    states = NEWAStates("unused.nc", output_vars=[FV.WS], check_input_nans=False)
    grid_points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    values = np.array(
        [
            [[7.0], [10.0]],
            [[np.nan], [11.0]],
            [[7.0], [11.0]],
            [[7.0], [12.0]],
        ]
    )

    result = states.interpolate_data(
        MData(),
        [FV.X, FV.Y],
        values,
        np.array([[0.8, 0.1]]),
        [FV.WS],
        state_labels=np.array(["state-0", "state-1"]),
        gpts=grid_points,
    )

    np.testing.assert_allclose(result, [[[7.0], [10.9]]])


def test_newa_preserves_finite_boundary_values_between_states():
    states = NEWAStates("unused.nc", output_vars=[FV.WS], check_input_nans=False)
    grid_points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    values = np.array(
        [
            [[4.0], [10.0]],
            [[5.0], [np.nan]],
            [[6.0], [11.0]],
            [[7.0], [12.0]],
        ]
    )

    result = states.interpolate_data(
        MData(),
        [FV.X, FV.Y],
        values,
        np.array([[1.0, 0.0]]),
        [FV.WS],
        state_labels=np.array(["finite", "missing"]),
        gpts=grid_points,
    )

    np.testing.assert_allclose(result[:, 0], [[5.0]])
    assert np.isfinite(result[:, 1]).all()


def test_newa_recovers_source_points_rejected_by_linear_griddata():
    states = NEWAStates("unused.nc", output_vars=[FV.WS])
    grid_points = np.array(
        [
            [527641.3981037099, 6975685.023524016],
            [527749.0381092395, 7003595.903495733],
            [527811.6986173344, 7019545.854586328],
            [531749.6079805237, 7001586.549207918],
            [533693.7101425079, 6985629.205895866],
            [535658.8440108196, 6975653.049863696],
            [563852.1682889046, 7009440.208922766],
            [563866.4632408092, 7013427.22964292],
            [565727.8676016734, 6975537.119269336],
            [565735.4604211745, 6977529.878374044],
            [565918.6191978771, 7025380.3368212925],
        ]
    )
    values = np.arange(len(grid_points), dtype=float)[:, None]

    result = states.interpolate_data(
        MData(),
        [FV.X, FV.Y],
        values,
        grid_points,
        [FV.WS],
        gpts=grid_points,
    )

    np.testing.assert_allclose(result, values)


def test_newa_does_not_fill_outside_original_convex_hull():
    states = NEWAStates("unused.nc", output_vars=[FV.WS], check_input_nans=False)
    grid_points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.25, 0.25]])
    values = np.array([[0.0], [1.0], [1.0], [np.nan]])

    with pytest.raises(ValueError, match="Interpolation method 'linear' failed"):
        states.interpolate_data(
            MData(),
            [FV.X, FV.Y],
            values,
            np.array([[0.9, 0.9]]),
            [FV.WS],
            gpts=grid_points,
        )


def test_newa_fills_missing_source_hull_gap_in_three_dimensions():
    states = NEWAStates("unused.nc", output_vars=[FV.WS], check_input_nans=False)
    grid_points = np.indices((2, 2, 2)).reshape(3, -1).T.astype(float)
    values = np.full((len(grid_points), 1), 7.0)
    values[np.all(grid_points == [1.0, 0.0, 0.0], axis=1)] = np.nan

    result = states.interpolate_data(
        MData(),
        [FV.X, FV.Y, FV.H],
        values,
        np.array([[0.8, 0.1, 0.1]]),
        [FV.WS],
        gpts=grid_points,
    )

    np.testing.assert_allclose(result, [[7.0]])
