from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.models.outputs import grids


@pytest.fixture
def farm_results():
    return xr.Dataset(
        {
            FV.X: ((FC.STATE, FC.TURBINE), [[0.0], [10.0], [20.0]]),
            FV.Y: ((FC.STATE, FC.TURBINE), [[0.0], [20.0], [40.0]]),
            FV.H: ((FC.STATE, FC.TURBINE), [[80.0], [90.0], [100.0]]),
        },
        coords={FC.STATE: [10, 20, 30]},
    )


@pytest.mark.parametrize("orientation", ["xy", "xz", "yz"])
def test_grid_coordinates_are_static(farm_results, orientation):
    grid_function = getattr(grids, f"get_grid_{orientation}")
    positions = grid_function(farm_results, n_img_points=(2, 3))
    grid_points = positions[-1]
    assert grid_points.shape == (6, 3)
    assert grid_points.nbytes == 6 * 3 * 8
    if orientation == "xy":
        expected = np.array(
            [
                [first, second, positions[2]]
                for first in positions[0]
                for second in positions[1]
            ]
        )
    elif orientation == "xz":
        expected = np.array(
            [
                [first, positions[1], second]
                for first in positions[0]
                for second in positions[2]
            ]
        )
    else:
        expected = np.array(
            [
                [positions[0], first, second]
                for first in positions[1]
                for second in positions[2]
            ]
        )
    np.testing.assert_allclose(grid_points, expected, atol=1e-12)


@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
@pytest.mark.parametrize("state_mean", [False, True])
def test_grid_coordinates_convert_to_xarray(farm_results, plane, state_mean):
    grid = getattr(grids, f"get_grid_{plane}")(farm_results, n_img_points=(2, 3))
    values = np.arange(18).reshape(3, 6)
    points = xr.Dataset(
        {FV.WS: ((FC.STATE, FC.POINT), values)},
        coords={FC.STATE: farm_results[FC.STATE]},
    )
    result = grids.data2xr(*grid[:3], points, state_mean=state_mean)
    normal = next(axis for axis in "xyz" if axis not in plane)
    assert result.attrs[normal] == grid["xyz".index(normal)]
    dims = tuple(reversed(plane))
    expected = values.reshape(3, 2, 3).transpose(0, 2, 1)
    if state_mean:
        expected = expected.mean(axis=0)
    else:
        dims = (FC.STATE, *dims)
        np.testing.assert_array_equal(result[FC.STATE], points[FC.STATE])
    assert result[FV.WS].dims == dims
    np.testing.assert_array_equal(result[FV.WS], expected)


def test_xy_grid_memory_does_not_scale_with_states(monkeypatch):
    original_zeros = np.zeros

    def static_zeros(shape, **kwargs):
        assert len(shape) == 3
        return original_zeros(shape, **kwargs)

    monkeypatch.setattr(grids.np, "zeros", static_zeros)
    grid_points = grids.get_grid_xy(
        SimpleNamespace(sizes={FC.STATE: 1090512}),
        n_img_points=(216, 300),
        xmin=0.0,
        xmax=215.0,
        ymin=0.0,
        ymax=299.0,
        z=100.0,
    )[-1]
    assert grid_points.shape == (64800, 3)
    assert grid_points.nbytes == 1555200


@pytest.mark.parametrize("orientation", ["xy", "xz", "yz"])
def test_grid_selection_conflict_is_rejected(farm_results, orientation):
    with pytest.raises(ValueError, match="Choose either"):
        getattr(grids, f"get_grid_{orientation}")(
            farm_results,
            n_img_points=(2, 3),
            states_sel=[10],
            states_isel=[0],
        )


def test_selected_states_determine_xy_bounds(farm_results):
    x_pos, y_pos, z_pos, grid_points = grids.get_grid_xy(
        farm_results,
        n_img_points=(2, 3),
        states_isel=[1],
        xspace=1.0,
        yspace=2.0,
    )
    np.testing.assert_allclose(x_pos, [9.0, 11.0])
    np.testing.assert_allclose(y_pos, [18.0, 20.0, 22.0])
    assert z_pos == 90.0
    assert grid_points.shape == (6, 3)


@pytest.mark.parametrize("orientation", ["xy", "xz", "yz"])
@pytest.mark.parametrize("duplicate", [False, True])
def test_grid_selects_scalar_datetime_position(farm_results, orientation, duplicate):
    labels = pd.date_range("2020", periods=3).to_numpy(copy=True)
    if duplicate:
        labels[1] = labels[0]
    farm_results = farm_results.assign_coords({FC.STATE: labels})
    grid = getattr(grids, f"get_grid_{orientation}")
    expected = grid(farm_results.isel({FC.STATE: [1]}), n_img_points=(2, 3))
    selected = grid(farm_results, n_img_points=(2, 3), states_isel=np.int64(1))
    for actual, reference in zip(selected, expected):
        np.testing.assert_array_equal(actual, reference)


@pytest.fixture
def flow_algorithm():
    states = foxes.input.states.StatesTable(
        data_source=pd.DataFrame(
            {
                FV.WS: [6.0, 7.0, 8.0, 9.0, 10.0],
                FV.WEIGHT: [0.1, 0.2, 0.3, 0.15, 0.25],
            },
            index=[10, 20, 30, 40, 50],
        ),
        output_vars=[FV.WS, FV.WD, FV.TI, FV.RHO],
        fixed_vars={FV.WD: 270.0, FV.TI: 0.06, FV.RHO: 1.225},
    )
    farm = foxes.WindFarm()
    farm.add_turbine(
        foxes.Turbine(xy=[0.0, 0.0], H=100.0, D=100.0, turbine_models=["null_type"]),
        verbosity=0,
    )
    return foxes.algorithms.Downwind(
        farm, states, rotor_model="centre", wake_models=[], verbosity=0
    )


@pytest.mark.parametrize("orientation", ["xy", "xz", "yz"])
@pytest.mark.parametrize(
    "selection",
    [None, {"states_sel": [40, 20]}, {"states_isel": [3, 1]}, {"states_sel": [30]}],
)
def test_flow_slices_use_static_points_across_chunks(
    flow_algorithm, orientation, selection
):
    selection = {} if selection is None else selection
    all_states = np.array([10, 20, 30, 40, 50])
    selected_states = selection.get(
        "states_sel", all_states[selection.get("states_isel", slice(None))]
    )
    selected_indices = (np.asarray(selected_states) - 10) // 10
    expected_speeds = np.array([6.0, 7.0, 8.0, 9.0, 10.0])[selected_indices]
    expected_weights = np.array([0.1, 0.2, 0.3, 0.15, 0.25])[selected_indices]
    expected_mean = np.dot(expected_weights, expected_speeds)
    with foxes.Engine.new(
        "numpy", chunk_size_states=2, chunk_size_points=2, verbosity=0
    ):
        # Null turbines have no power fields; retain the available point inputs.
        farm_data = flow_algorithm.calc_farm(outputs="farm_results_all", finalize=False)

        mean_output = flow_algorithm.calc_outputs(
            farm_results=farm_data,
            outputs=foxes.models.outputs.FlowPlots2D(
                plane=orientation,
                reduction="mean",
                plot=False,
                data_format="numpy",
                grid_pars={"n_img_points": (2, 3)},
                **selection,
            ),
        )
        state_output = flow_algorithm.calc_outputs(
            farm_results=farm_data,
            outputs=foxes.models.outputs.FlowPlots2D(
                plane=orientation,
                reduction="states",
                plot=False,
                data_format="numpy",
                grid_pars={"n_img_points": (2, 3)},
                **selection,
            ),
        )
    assert mean_output[-1][-1].shape == (6, 3)
    mean_ws_index = mean_output[0]["variables"].index(FV.WS)
    np.testing.assert_allclose(mean_output[1][:, :, mean_ws_index], expected_mean)
    np.testing.assert_array_equal(state_output[2], selected_states)
    assert state_output[-1][-1].shape == (6, 3)
    state_ws_index = state_output[0]["variables"].index(FV.WS)
    np.testing.assert_allclose(
        state_output[1][:, :, :, state_ws_index],
        np.broadcast_to(
            np.array(expected_speeds)[:, None, None], (len(selected_states), 2, 3)
        ),
    )
