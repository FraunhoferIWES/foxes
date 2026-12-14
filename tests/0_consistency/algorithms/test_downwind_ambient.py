import numpy as np
import pytest
import xarray as xr

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.core import TData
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
