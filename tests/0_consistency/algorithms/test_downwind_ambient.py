import numpy as np
import pytest
import xarray as xr

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.core import TData
from foxes.core.wake_frame import _targets_within_wake_length, _wake_target_radii
from foxes.models.outputs import FarmResultsOutput


@pytest.fixture(params=[foxes.algorithms.Downwind, foxes.algorithms.Iterative])
def ambient_algorithm(request):
    farm = foxes.WindFarm()
    for position in ([0.0, 0.0], [630.0, 0.0]):
        farm.add_turbine(
            foxes.Turbine(xy=position, H=90.0, D=126.0, turbine_models=["NREL5MW"]),
            verbosity=0,
        )
    states = foxes.input.states.SingleStateStates(ws=8.0, wd=270.0, ti=0.08, rho=1.225)
    return request.param(
        farm,
        states,
        rotor_model="centre",
        wake_models=["Bastankhah2014_linear_lim_k005"],
        verbosity=0,
    )


@pytest.mark.parametrize("include_waked", [False, True])
@pytest.mark.parametrize("calculation", ["farm", "points"])
def test_ambient_variables_follow_output_selection(
    ambient_algorithm, calculation, include_waked
):
    if calculation == "farm":
        variables = [FV.AMB_P, FV.P] if include_waked else [FV.AMB_P]
        output = FarmResultsOutput(variables=variables)
    else:
        variables = [FV.AMB_WS, FV.WS] if include_waked else [FV.AMB_WS]
        output = foxes.models.outputs.PointResultsOutput(variables=variables)
    with foxes.Engine.new("single", verbosity=0):
        results = ambient_algorithm.calc_farm(
            ambient=True,
            outputs=output if calculation == "farm" else "farm_results_all",
        )
        if calculation == "points":
            results = ambient_algorithm.calc_points(
                results,
                np.array([[800.0, 0.0, 90.0]]),
                ambient=True,
                outputs=output,
            )

    result_dimension = FC.TURBINE if calculation == "farm" else FC.POINT
    pairs = [
        (variable, ambient)
        for variable, ambient in FV.var2amb.items()
        if ambient in results
    ]
    assert pairs
    if calculation == "farm":
        assert FV.AMB_P in results
        assert results[FV.AMB_P].min() > 0.0
    for variable, ambient in pairs:
        assert results[ambient].dims == (FC.STATE, result_dimension)
        if include_waked:
            assert variable in results
            assert results[variable].dims == results[ambient].dims
            np.testing.assert_allclose(results[variable], results[ambient])
        else:
            assert variable not in results


@pytest.mark.parametrize("calculation", ["farm", "points"])
def test_point_variables_respect_outputs(ambient_algorithm, calculation):
    with foxes.Engine.new("single", verbosity=0):
        if calculation == "farm":
            results = ambient_algorithm.calc_farm(
                ambient=True, outputs=FarmResultsOutput(variables=[FV.P, FV.AMB_P])
            )
            assert FV.P in results and FV.AMB_P in results
            assert FV.WS not in results and FV.AMB_WS not in results
        else:
            farm_results = ambient_algorithm.calc_farm(ambient=True)
            results = ambient_algorithm.calc_points(
                farm_results,
                np.array([[800.0, 0.0, 90.0]]),
                ambient=True,
                outputs=foxes.models.outputs.PointResultsOutput(
                    variables=[FV.WS, FV.AMB_WS]
                ),
            )
            assert FV.WS in results and FV.AMB_WS in results
            assert FV.WD not in results and FV.AMB_WD not in results


@pytest.mark.parametrize("calculation", ["farm", "points"])
def test_point_output_selection_does_not_disable_wakes(ambient_algorithm, calculation):
    with foxes.Engine.new("single", verbosity=0):
        farm_results = ambient_algorithm.calc_farm(
            outputs="farm_results_all" if calculation == "points" else "farm_results"
        )
        if calculation == "farm":
            assert (farm_results[FV.P] < farm_results[FV.AMB_P]).any()
        else:
            points = np.array([[800.0, 0.0, 90.0]])
            selected = ambient_algorithm.calc_points(
                farm_results,
                points,
                outputs=foxes.models.outputs.PointResultsOutput(variables=[FV.WS]),
            )
            full = ambient_algorithm.calc_points(
                farm_results,
                points,
                outputs=foxes.models.outputs.PointResultsOutput(
                    variables=[FV.WS, FV.AMB_WS]
                ),
            )
            xr.testing.assert_identical(selected[FV.WS], full[FV.WS])
            assert (full[FV.WS] < full[FV.AMB_WS]).any()


def test_waked_points_require_farm_results(ambient_algorithm):
    with foxes.Engine.new("single", verbosity=0):
        with pytest.raises(ValueError, match="without farm results"):
            ambient_algorithm.calc_points(None, np.array([[800.0, 0.0, 90.0]]))


def test_wake_cutoff_keeps_any_point_in_any_state_across_blocks():
    points = np.full((3, 20_000, 2, 3), 10_000.0)
    source = np.array([[0.0, 0.0, 0.0], [300.0, 0.0, 0.0], [-300.0, 0.0, 0.0]])
    points[0, 2, 0] = [3.0, 0.0, 4.0]
    points[0, 3, 0] = [np.nextafter(5.0, np.inf), 0.0, 0.0]
    points[1, 4, 0] = [300.0, 0.0, np.nan]
    points[2, -2, 1] = [-300.0, 3.0, 4.0]

    selected = _targets_within_wake_length(points, source, 5.0)

    np.testing.assert_array_equal(np.flatnonzero(selected), [2, 19_998])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hub_prefilter_preserves_exact_rotor_cutoff(dtype):
    source = np.zeros((2, 3), dtype=dtype)
    hubs = np.zeros((2, 6, 3), dtype=dtype)
    hubs[..., 0] = [2, 10, 5, 6, 9, 2]
    points = np.broadcast_to(hubs[:, :, None], (2, 6, 2, 3)).copy()
    # Cover clear hits/misses, both directions across the hub cutoff, and NaNs.
    points[:, 2, :, 0] = np.nextafter(dtype(5), dtype(6))
    points[1, 3, 1, 0] = 5
    points[1, 4, 1, 0] = 4
    points[:, 5] = np.nan
    radii = _wake_target_radii(points, hubs)

    selected = _targets_within_wake_length(points, source, 5.0, (hubs, radii))

    np.testing.assert_array_equal(selected, [True, False, False, True, True, False])


def test_hub_prefilter_preserves_cutoff_with_higher_precision_points():
    hubs = np.array([[[1, 1, 0]]], dtype=np.float32)
    points = np.repeat(hubs[:, :, None].astype(np.float64), 2, axis=2)
    source = np.zeros((1, 3), dtype=np.float32)
    # Float32 hub distance rounds below the cutoff; float64 points are outside.
    limit = (float(np.sqrt(np.float32(2))) + np.sqrt(2.0)) / 2
    bounds = (hubs, _wake_target_radii(points, hubs))

    np.testing.assert_array_equal(
        _targets_within_wake_length(points, source, limit, bounds), [False]
    )


@pytest.mark.parametrize(
    "algorithm", [foxes.algorithms.Downwind, foxes.algorithms.Iterative]
)
def test_finite_wake_cutoff_preserves_results_and_reuses_full_target_views(
    algorithm, monkeypatch
):
    farm = foxes.WindFarm()
    for x in (0.0, 500.0, 1300.0):
        farm.add_turbine(
            foxes.Turbine([x, 0.0], H=90.0, D=126.0, turbine_models=["NREL5MW"]),
            verbosity=0,
        )
    states = foxes.input.states.SingleStateStates(ws=8.0, wd=270.0, ti=0.08, rho=1.225)
    algo = algorithm(
        farm,
        states,
        wake_models=["Jensen_linear_k007"],
        max_wake_length_km=0.6,
        verbosity=0,
    )
    get_subset = TData.get_targets_subset
    full_subsets = []

    def check_subset(self, selection):
        subset = get_subset(self, selection)
        if subset.n_targets == self.n_targets:
            assert np.shares_memory(subset[FC.TARGETS], self[FC.TARGETS])
            full_subsets.append(subset.n_targets)
        return subset

    monkeypatch.setattr(TData, "get_targets_subset", check_subset)
    with foxes.Engine.new("single", verbosity=0):
        farm_results = algo.calc_farm(outputs="farm_results_all")
        # Both points are in range of the second turbine; one is exactly on the limit.
        near = algo.calc_points(farm_results, np.array([[550, 0, 90], [1100, 0, 90]]))
        # A partial subset must scatter the exact same deficits into the original order.
        mixed = algo.calc_points(
            farm_results,
            np.array([[1100.1, 0, 90], [550, 0, 90], [5000, 0, 90], [1100, 0, 90]]),
        )

    assert 2 in full_subsets
    np.testing.assert_array_equal(
        farm_results[FV.REWS].values < farm_results[FV.AMB_REWS].values,
        [[False, True, False]],
    )
    assert np.all(near[FV.WS].values < near[FV.AMB_WS].values)
    np.testing.assert_array_equal(mixed[FV.WS].values[:, [1, 3]], near[FV.WS].values)
    np.testing.assert_array_equal(
        mixed[FV.WS].values[:, [0, 2]], mixed[FV.AMB_WS].values[:, [0, 2]]
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_downwind_wakes_use_combined_source_conditions(reverse, monkeypatch):
    # The cutoff isolates the A-to-B and B-to-C wakes.
    farm = foxes.WindFarm()
    for x in (0.0, 630.0, 1260.0):
        farm.add_turbine(
            foxes.Turbine([x, 0.0], H=90.0, D=126.0, turbine_models=["NREL5MW"]),
            verbosity=0,
        )
    states = foxes.input.states.SingleStateStates(ws=8.0, wd=270.0, ti=0.08, rho=1.225)
    wake_models = ["Niayifar", "IECTI2019_max"]
    if reverse:
        wake_models.reverse()
    algo = foxes.algorithms.Downwind(
        farm,
        states,
        wake_models=wake_models,
        rotor_model="centre",
        partial_wakes="rotor_points",
        max_wake_length_km=0.8,
        verbosity=0,
    )

    # A needs a target subset; B can use its existing slice to reach C.
    get_subset = TData.get_targets_subset

    def partial_only(self, selection):
        np.testing.assert_array_equal(selection, [True, False])
        return get_subset(self, selection)

    with foxes.Engine.new("single", verbosity=0):
        with monkeypatch.context() as patch:
            patch.setattr(TData, "get_targets_subset", partial_only)
            farm_results = algo.calc_farm(outputs="farm_results_all")

        # Point evaluation uses the final CT, TI and REWS of B to wake C.
        point_results = algo.calc_points(farm_results, np.array([[1260.0, 0.0, 90.0]]))

    assert farm_results[FV.TI].isel(turbine=1).item() > 0.08
    assert farm_results[FV.REWS].isel(turbine=1).item() < 8.0
    for farm_var, point_var in ((FV.REWS, FV.WS), (FV.TI, FV.TI)):
        np.testing.assert_allclose(
            farm_results[farm_var].isel(turbine=2),
            point_results[point_var].isel(point=0),
        )
