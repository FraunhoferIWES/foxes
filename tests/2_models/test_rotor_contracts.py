from types import SimpleNamespace
from weakref import ref

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.core import FData, MData, TData
from foxes.models.rotor_models import (
    CentreRotor,
    DirectMDataInfusion,
    ExplicitRotor,
    GridRotor,
    HorizontalLineRotor,
    VerticalLineRotor,
)
from foxes.utils import uv2wd, wd2uv


@pytest.mark.parametrize(
    "algorithm, rotor, wakes",
    [
        (foxes.algorithms.Downwind, "centre", True),
        (foxes.algorithms.Downwind, "grid4", True),
        (foxes.algorithms.Downwind, "vertical1", False),
        (foxes.algorithms.Iterative, "grid1", False),
    ],
)
def test_rotor_uses_commanded_yaw_and_preserves_ambient(algorithm, rotor, wakes):
    # Changing the flow direction reverses the downwind turbine order.
    direction = np.array([270.0, 90.0])
    yaw_misalignment = np.array([[30.0, 10.0, 20.0], [0.0, 25.0, 5.0]])
    book = foxes.ModelBook()
    set_yaw = foxes.models.turbine_models.SetFarmVars()
    set_yaw.add_var(FV.YAWM, yaw_misalignment)
    book.turbine_models["set_yaw"] = set_yaw
    farm = foxes.WindFarm()
    for x in (0.0, 1000.0, 2000.0):
        farm.add_turbine(
            foxes.Turbine([x, 0], turbine_models=["set_yaw", "yawm2yaw", "DTU10MW"]),
            verbosity=0,
        )
    wind = pd.DataFrame({FV.WS: 8.0, FV.WD: direction, FV.TI: 0.07, FV.RHO: 1.225})
    states = foxes.input.states.StatesTable(wind, output_vars=list(wind))
    algo = algorithm(
        farm,
        states,
        rotor_model=rotor,
        mbook=book,
        verbosity=0,
        wake_models=["Bastankhah2014_linear_k004"] if wakes else [],
    )
    with foxes.Engine.new("numpy", verbosity=0):
        results = algo.calc_farm(outputs="farm_results_all")

    # Ambient values are yawed but independent of later wake evaluations.
    expected = 8.0 * np.cos(np.deg2rad(yaw_misalignment))
    np.testing.assert_allclose(
        results[FV.YAW], (direction[:, None] + yaw_misalignment) % 360
    )
    np.testing.assert_allclose(results[FV.AMB_REWS], expected)
    if wakes:
        np.testing.assert_allclose(
            results[FV.REWS].values[[0, 1], [0, 2]], expected[[0, 1], [0, 2]]
        )
        assert np.all(results[FV.REWS].values[:, 1] < expected[:, 1])
    else:
        np.testing.assert_allclose(results[FV.REWS], expected)


@pytest.mark.parametrize("rotor", ["centre", "direct_mdata"])
def test_reused_rotor_resolves_fields_for_current_states(rotor):
    book = foxes.ModelBook()
    farm = foxes.WindFarm()
    farm.add_turbine(foxes.Turbine([0, 0], turbine_models=["DTU10MW"]), verbosity=0)
    for extra in (True, False):
        wind = pd.DataFrame(
            {FV.WS: [8.0, 9.0], FV.WD: 270.0, FV.TI: 0.07, FV.RHO: 1.225}
        )
        if extra:
            wind[FV.TKE] = 0.5
        states = foxes.input.states.StatesTable(wind, output_vars=list(wind))
        algo = foxes.algorithms.Downwind(
            farm, states, rotor_model=rotor, wake_models=[], mbook=book, verbosity=0
        )
        with foxes.Engine.new("numpy", verbosity=0):
            results = algo.calc_farm(outputs="farm_results_all")
        assert (FV.TKE in results) == extra
        np.testing.assert_allclose(results[FV.REWS].values[:, 0], wind[FV.WS])


@pytest.mark.parametrize("wakes", [[], ["Bastankhah2014_linear_k004"]])
def test_sequential_yaw_controller_uses_unprojected_speed(wakes):
    # The second state completes the averaging window and moves the yaw target.
    book = foxes.ModelBook()
    book.turbine_models["yaw_control"] = foxes.models.turbine_models.YawController(
        avg_time=2, max_yawm=0.1, max_yaw_rate=30
    )
    farm = foxes.WindFarm()
    farm.add_turbine(
        foxes.Turbine([0, 0], turbine_models=["yaw_control", "DTU10MW"]), verbosity=0
    )
    farm.add_turbine(
        foxes.Turbine([1000, 2000], turbine_models=["yaw_control", "DTU10MW"]),
        verbosity=0,
    )
    wind = pd.DataFrame(
        {FV.WS: [4.0, 8.0], FV.WD: [270.0, 260.0], FV.TI: 0.07, FV.RHO: 1.225},
        index=pd.date_range("2025-01-01", periods=2, freq="s"),
    )
    states = foxes.input.states.StatesTable(wind, output_vars=list(wind))
    algo = foxes.algorithms.Sequential(
        farm, states, wake_models=wakes, mbook=book, verbosity=0
    )
    with foxes.Engine.new("numpy", verbosity=0):
        first, second = list(algo)

    expected_yaw = uv2wd(wd2uv(wind[FV.WD].values, wind[FV.WS].values).mean(axis=0))
    np.testing.assert_allclose(first[FV.YAW], 270.0)
    np.testing.assert_allclose(second[FV.YAW], expected_yaw)
    np.testing.assert_allclose(
        second[FV.REWS], 8.0 * np.cos(np.deg2rad(expected_yaw - 260.0))
    )


def test_sequential_yaw_history_follows_turbine_identity():
    class VaryingDirection(foxes.input.states.StatesTable):
        def calculate(self, algo, mdata, fdata, tdata):
            result = super().calculate(algo, mdata, fdata, tdata)
            result[FV.WD] += 10.0 * (tdata[FC.TARGETS][..., 0] > 500)
            return result

    book = foxes.ModelBook()
    book.turbine_models["yaw_control"] = foxes.models.turbine_models.YawController(
        avg_time=3
    )
    farm = foxes.WindFarm()
    for x in (0.0, 1000.0):
        farm.add_turbine(
            foxes.Turbine([x, 0], turbine_models=["yaw_control", "DTU10MW"]),
            verbosity=0,
        )
    wind = pd.DataFrame(
        {FV.WS: 8.0, FV.WD: [270.0, 90.0], FV.TI: 0.07, FV.RHO: 1.225},
        index=pd.date_range("2025-01-01", periods=2, freq="s"),
    )
    states = VaryingDirection(wind, output_vars=list(wind))
    algo = foxes.algorithms.Sequential(
        farm, states, wake_models=[], mbook=book, verbosity=0
    )
    with foxes.Engine.new("numpy", verbosity=0):
        first, second = list(algo)

    np.testing.assert_array_equal(first[FV.ORDER], [[0, 1]])
    np.testing.assert_array_equal(second[FV.ORDER], [[1, 0]])
    np.testing.assert_allclose(second[FV.YAW], first[FV.YAW])


@pytest.mark.parametrize(
    "rotor_model, partial_wakes, lateral_distance",
    [
        ("horizontal2", ["grid16"], 85),
        ("horizontal2", ["grid16", "rotor_points", "grid16"], 85),
        ("horizontal2", ["grid16", "rotor_points", "grid16"], 2000),
        ("centre", ["rotor_points", "rotor_points"], 85),
        ("centre", ["grid16", "rotor_points"], 85),
        ("horizontal2", ["centre", "centre"], 85),
    ],
)
def test_downwind_uses_refreshed_ambient_rotor_samples(
    rotor_model, partial_wakes, lateral_distance, monkeypatch
):
    class WakeTargetYaw(foxes.core.TurbineModel):
        def __init__(self, initial_yaw):
            super().__init__()
            self.initial_yaw = initial_yaw

        def output_farm_vars(self, algo):
            return [FV.YAW]

        def calculate(self, algo, mdata, fdata, st_sel):
            selected = isinstance(st_sel, tuple) and isinstance(st_sel[1], int)
            fdata[FV.YAW][st_sel] = 300.0 if selected else self.initial_yaw
            return {FV.YAW: fdata[FV.YAW]}

    class VaryingSpeed(foxes.input.states.StatesTable):
        def calculate(self, algo, mdata, fdata, tdata):
            result = super().calculate(algo, mdata, fdata, tdata)
            x = tdata[FC.TARGETS][..., 0]
            result[FV.WS] += 0.15 * np.abs(x - 500.0 * np.round(x / 500.0))
            return result

    farm = foxes.WindFarm()
    farm.add_turbine(foxes.Turbine([0, 0], turbine_models=["DTU10MW"]), verbosity=0)
    farm.add_turbine(foxes.Turbine([500, 0], turbine_models=["DTU10MW"]), verbosity=0)
    farm.add_turbine(
        foxes.Turbine([1000, lateral_distance], turbine_models=["wake_yaw", "DTU10MW"]),
        verbosity=0,
    )
    wind = pd.DataFrame({FV.WS: [8.0], FV.WD: [270.0], FV.TI: 0.07, FV.RHO: 1.225})
    wakes = [
        "Bastankhah2014_linear_k004",
        "Bastankhah2014_linear_k006",
        "Bastankhah2014_linear_k008",
    ][: len(partial_wakes)]
    results, contributions = [], []
    with foxes.Engine.new("numpy", verbosity=0):
        for initial_yaw in (270.0, 300.0):
            book = foxes.ModelBook()
            book.turbine_models["wake_yaw"] = WakeTargetYaw(initial_yaw)
            ground = book.ground_models["no_ground"]
            contribute = ground.contribute_to_farm_wakes
            count = []

            def count_contribution(*args):
                count.append(1)
                return contribute(*args)

            monkeypatch.setattr(ground, "contribute_to_farm_wakes", count_contribution)
            states = VaryingSpeed(wind, output_vars=list(wind))
            algo = foxes.algorithms.Downwind(
                farm,
                states,
                rotor_model=rotor_model,
                mbook=book,
                partial_wakes=partial_wakes,
                wake_models=wakes,
                max_wake_length_km=1.5,
                verbosity=0,
            )
            results.append(
                algo.calc_farm(outputs="farm_results_all").isel({FC.TURBINE: 2})
            )
            contributions.append(len(count))

    refreshed, reference = results
    np.testing.assert_allclose(refreshed[FV.YAW], 300.0)
    if rotor_model == "centre":
        np.testing.assert_allclose(refreshed[FV.AMB_REWS], 8.0 * np.cos(np.pi / 6))
    else:
        assert refreshed[FV.AMB_REWS].item() > 8.0
    if rotor_model == "centre" and partial_wakes[0] == "rotor_points":
        assert contributions[0] == contributions[1]
    elif lateral_distance <= 1000:
        assert contributions[0] > contributions[1]
    for var in (FV.REWS, FV.AMB_REWS):
        np.testing.assert_allclose(refreshed[var], reference[var])
    if lateral_distance > 1000:
        np.testing.assert_allclose(refreshed[FV.REWS], refreshed[FV.AMB_REWS])
    else:
        assert refreshed[FV.REWS].item() < refreshed[FV.AMB_REWS].item()


@pytest.mark.parametrize(
    "partial_wakes, target_xy, source_diameter",
    [
        pytest.param("rotor_points", (1000, 0), None, id="rotor-samples"),
        pytest.param("top_hat", (500, 130), 60.0, id="rotor-overlap"),
    ],
)
def test_downwind_refreshes_wake_targets_after_rotor_growth(
    partial_wakes, target_xy, source_diameter
):
    class GrowRotor(foxes.core.TurbineModel):
        def output_farm_vars(self, algo):
            return [FV.D, FV.YAW]

        def calculate(self, algo, mdata, fdata, st_sel):
            selected = isinstance(st_sel, tuple) and isinstance(st_sel[1], int)
            fdata[FV.D][st_sel] = 200.0 if selected else 20.0
            fdata[FV.YAW][st_sel] = 315.0
            return {FV.D: fdata[FV.D], FV.YAW: fdata[FV.YAW]}

    book = foxes.ModelBook()
    book.turbine_models["grow_rotor"] = GrowRotor()
    book.rotor_models["rotor_edges"] = ExplicitRotor(
        [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]], [0.5, 0.5]
    )
    farm = foxes.WindFarm()
    farm.add_turbine(
        foxes.Turbine([0, 0], D=source_diameter, turbine_models=["DTU10MW"]),
        verbosity=0,
    )
    farm.add_turbine(
        foxes.Turbine(target_xy, turbine_models=["grow_rotor", "DTU10MW"]),
        verbosity=0,
    )
    algo = foxes.algorithms.Downwind(
        farm,
        foxes.input.states.SingleStateStates(ws=8.0, wd=270.0, ti=0.07, rho=1.225),
        wake_models=["Jensen_linear_k007"],
        rotor_model="rotor_edges",
        partial_wakes=partial_wakes,
        max_wake_length_km=0.97,
        mbook=book,
        verbosity=0,
    )
    with foxes.Engine.new("numpy", verbosity=0):
        target = algo.calc_farm(outputs="farm_results_all").isel({FC.TURBINE: 1})

    # Growth brings either the sampled rotor edge or the overlap disk into range.
    assert target[FV.D].item() == 200.0
    assert target[FV.REWS].item() < target[FV.AMB_REWS].item()


def test_iterative_releases_each_wake_buffer_before_refreshing_rotors(monkeypatch):
    book = foxes.ModelBook()
    ground = book.ground_models["no_ground"]
    partial = book.partial_wakes["rotor_points"]
    rotor = book.rotor_models["centre"]
    finalize = ground.finalize_farm_wakes
    new_wake_deltas = partial.new_wake_deltas
    calculate = rotor.calculate
    events = []
    buffers = []

    def record_allocation(*args):
        assert all(buffer() is None for buffer in buffers)
        new = new_wake_deltas(*args)
        buffers.extend(ref(delta) for delta in new.values())
        events.append(("allocate", args[-1].name))
        return new

    def record_finalize(*args):
        wmodel, downwind_index, _ = args[-3:]
        events.append((wmodel.name, downwind_index))
        return finalize(*args)

    def record_calculate(*args, **kwargs):
        if kwargs.get("downwind_index") is not None:
            assert all(buffer() is None for buffer in buffers)
            events.append(("rotor", kwargs["downwind_index"]))
        return calculate(*args, **kwargs)

    monkeypatch.setattr(ground, "finalize_farm_wakes", record_finalize)
    monkeypatch.setattr(partial, "new_wake_deltas", record_allocation)
    monkeypatch.setattr(rotor, "calculate", record_calculate)
    set_yawm = foxes.models.turbine_models.SetFarmVars()
    set_yawm.add_var(FV.YAWM, np.array([[0.0, 10.0]]))
    book.turbine_models["set_yawm"] = set_yawm
    farm = foxes.WindFarm()
    for x in (0.0, 500.0):
        farm.add_turbine(
            foxes.Turbine([x, 0], turbine_models=["set_yawm", "yawm2yaw", "DTU10MW"]),
            verbosity=0,
        )
    wake_models = ["Bastankhah2014_linear_k004", "IECTI2019_max"]
    with foxes.Engine.new("numpy", verbosity=0):
        algo = foxes.algorithms.Iterative(
            farm,
            foxes.input.states.SingleStateStates(ws=8.0, wd=270.0, ti=0.07, rho=1.225),
            mbook=book,
            partial_wakes="rotor_points",
            wake_models=wake_models,
            max_it=0,
            verbosity=0,
        )
        algo.calc_farm()

    first, second = wake_models
    assert events == [
        ("allocate", first),
        (first, 0),
        (first, 1),
        ("allocate", second),
        (second, 0),
        (second, 1),
        ("rotor", 0),
        ("rotor", 1),
    ]


@pytest.mark.parametrize("n_points", [1, 2])
def test_rotor_moments_clip_after_aggregation_and_honor_copy_flags(n_points):
    # The mixed-flow state distinguishes aggregate clipping from point clipping.
    projections = np.array([[-8.0, -8.0], [8.0, -4.0]])[:, :n_points]
    calc_vars = [FV.WD, FV.REWS, FV.REWS2, FV.REWS3]
    rotor = CentreRotor(calc_vars=calc_vars)
    algo = SimpleNamespace(n_turbines=2)
    rotor.initialize(algo)
    mdata = MData({FC.STATE: np.arange(2)}, {FC.STATE: (FC.STATE,)})
    farm = {v: np.full((2, 2), 250.0 if v == FV.WD else 7.0) for v in calc_vars}
    farm[FV.YAW] = np.full((2, 2), 270.0)
    farm[FV.WEIGHT] = np.full((2, 2), 0.5)
    farm[FV.AMB_REWS] = np.full((2, 2), 6.0)
    fdata = FData(farm, {v: (FC.STATE, FC.TURBINE) for v in farm})
    fields = {
        FV.WS: np.abs(projections[:, None, :]),
        FV.WD: np.where(projections < 0, 90.0, 270.0)[:, None, :],
        FV.WEIGHT: np.full((2, 1, n_points), 0.5),
    }
    weights = np.full(n_points, 1 / n_points)
    tdata = TData.from_tpoints(
        np.zeros((2, 1, n_points, 3)),
        weights,
        data=fields,
        dims={v: (FC.STATE, FC.TARGET, FC.TPOINT) for v in fields},
    )
    rotor.eval_rpoint_results(
        algo,
        mdata,
        fdata,
        tdata,
        weights,
        downwind_index=1,
        set_wd=True,
        copy_to_ambient=True,
    )

    # Reverse-flow contributions are signed, including for the second moment.
    expected = [8.0, 8.0, 8.0] if n_points == 1 else [2.0, np.sqrt(24), np.cbrt(224)]
    for v, value in zip(calc_vars[1:], expected):
        np.testing.assert_allclose(fdata[v][:, 1], [0.0, value])
    np.testing.assert_allclose(fdata[FV.WD], [[250.0, 90.0], [250.0, 270.0]])
    np.testing.assert_allclose(fdata[FV.AMB_REWS], [[6.0, 0.0], [6.0, expected[0]]])


def test_direct_infusion_replaces_only_selected_turbine():
    # Give each turbine distinct wind values so a wrong slice is observable.
    farm = foxes.WindFarm()
    for x in (0.0, 1000.0):
        farm.add_turbine(foxes.Turbine([x, 0], turbine_models=["DTU10MW"]), verbosity=0)
    states = foxes.input.states.SingleStateStates(ws=8.0, wd=270.0, ti=0.07, rho=1.225)
    algo = foxes.algorithms.Downwind(farm, states, wake_models=[], verbosity=0)
    mapping = {FV.WS: FV.WS, FV.WD: FV.WD}
    rotor = DirectMDataInfusion(
        svars2mdvars=mapping, mdata_vars=["wind"], calc_vars=[FV.REWS, FV.WD]
    )
    rotor.initialize(algo)
    wind = np.array(
        [
            [[8.0, 270.0, 0.5], [10.0, 270.0, 0.5]],
            [[9.0, 270.0, 0.5], [11.0, 270.0, 0.5]],
        ]
    )
    mdata = MData(
        {
            FC.STATE: np.arange(2),
            "fields": np.array([FV.WS, FV.WD, FV.WEIGHT]),
            "wind": wind,
        },
        {
            FC.STATE: (FC.STATE,),
            "fields": ("fields",),
            "wind": (FC.STATE, FC.TURBINE, "fields"),
        },
        states_i0=0,
        chunki_states=0,
        chunki_points=0,
    )
    fdata = FData(
        {FV.YAW: np.full((2, 2), 270.0), FV.TXYH: np.zeros((2, 2, 3))},
        {FV.YAW: (FC.STATE, FC.TURBINE), FV.TXYH: (FC.STATE, FC.TURBINE, FC.XYH)},
    )
    rotor.calculate(algo, mdata, fdata, store=True)

    # Later data for other turbines must not leak into the selected cache write.
    wind[:, :, 0] += 2
    rotor.calculate(
        algo, mdata, fdata, rpoint_weights=np.ones(1), store=True, downwind_index=1
    )
    expected = [[8.0, 12.0], [9.0, 13.0]]
    np.testing.assert_allclose(fdata[FV.AMB_REWS], expected)
    cached = algo.get_from_chunk_store(FC.AMB_ROTOR_RES, mdata=mdata)
    np.testing.assert_allclose(cached[FV.WS][:, :, 0], expected)
    assert FV.WEIGHT not in mapping


def test_direct_infusion_preserves_turbine_identity_and_state_weights():
    class PackedStates(foxes.input.states.StatesTable):
        def load_data(self, algo, loaded_data, **kwargs):
            super().load_data(algo, loaded_data, **kwargs)
            loaded_data["coords"]["site"] = np.arange(2)
            loaded_data["coords"]["field"] = np.array([FV.WS])
            loaded_data["data_vars"]["packed_wind"] = (
                (FC.STATE, "site", "field"),
                np.array([[[5.0], [11.0]], [[6.0], [12.0]]]),
            )

    farm = foxes.WindFarm()
    for x in (0.0, 1000.0):
        farm.add_turbine(foxes.Turbine([x, 0], turbine_models=["DTU10MW"]), verbosity=0)
    fixed = {FV.WD: 90.0, FV.TI: 0.07, FV.RHO: 1.225}
    wind = pd.DataFrame({FV.WS: [8.0, 8.0], FV.WEIGHT: [0.9, 0.1]})
    states = PackedStates(wind, output_vars=[FV.WS, *fixed], fixed_vars=fixed)
    book = foxes.ModelBook()
    book.rotor_models["packed"] = DirectMDataInfusion(
        mdata_vars=["packed_wind"], turbine_coord="site"
    )
    algo = foxes.algorithms.Downwind(
        farm, states, rotor_model="packed", mbook=book, wake_models=[], verbosity=0
    )
    with foxes.Engine.new("numpy", verbosity=0):
        results = algo.calc_farm(outputs="farm_results_all")

    np.testing.assert_array_equal(results[FV.ORDER], [[1, 0], [1, 0]])
    np.testing.assert_allclose(results[FV.REWS], [[5.0, 11.0], [6.0, 12.0]])
    assert results[FV.WEIGHT].dims == (FC.STATE,)
    np.testing.assert_allclose(results[FV.WEIGHT], [0.9, 0.1])


@pytest.mark.parametrize("rotor", ["centre", "direct_mdata"])
def test_wake_run_honors_explicit_rotor_weights(rotor):
    farm = foxes.WindFarm()
    for x in (0.0, 1000.0):
        farm.add_turbine(foxes.Turbine([x, 0], turbine_models=["DTU10MW"]), verbosity=0)
    wind = pd.DataFrame({FV.WS: [8.0], FV.WD: 270.0, FV.TI: 0.07, FV.RHO: 1.225})
    states = foxes.input.states.StatesTable(wind, output_vars=list(wind))
    algo = foxes.algorithms.Downwind(
        farm,
        states,
        rotor_model=rotor,
        wake_models=["Bastankhah2014_linear_k004"],
        verbosity=0,
    )
    with foxes.Engine.new("numpy", verbosity=0):
        results = algo.calc_farm(
            calc_parameters={rotor: {"rpoint_weights": np.ones(1)}}
        )

    np.testing.assert_allclose(results[FV.REWS].values[:, 0], 8.0)
    assert results[FV.REWS].values[0, 1] < 8.0


def test_explicit_calc_vars_reject_missing_required_moment():
    book = foxes.ModelBook()
    curve = pd.DataFrame(
        {"ws": [0.0, 4.0, 8.0, 12.0, 25.0], "P": [0, 100, 500, 1000, 1000], "ct": 0.8}
    )
    book.turbine_types["cubic_power"] = foxes.models.turbine_types.PCtFile(
        curve, D=100, H=100, P_nominal=1000, var_ws_P=FV.REWS3
    )
    book.rotor_models["custom"] = CentreRotor(calc_vars=[FV.REWS, FV.TI, FV.RHO])
    farm = foxes.WindFarm()
    farm.add_turbine(foxes.Turbine([0, 0], turbine_models=["cubic_power"]), verbosity=0)
    states = foxes.input.states.SingleStateStates(ws=8, wd=270, ti=0.07, rho=1.225)
    algo = foxes.algorithms.Downwind(
        farm, states, rotor_model="custom", mbook=book, wake_models=[], verbosity=0
    )
    with foxes.Engine.new("numpy", verbosity=0):
        with pytest.raises(ValueError, match="calc_vars is missing.*REWS3"):
            algo.calc_farm()


@pytest.mark.parametrize(
    "points, weights, field",
    [
        ([], [], "points"),
        ([[0, 0, 0]], [0.2, 0.8], "weights"),
        ([[0, 0, 0], [0, 1, 0]], [-0.25, 1.25], "weights"),
        ([[0, 0, 0]], [0.5], "weights"),
    ],
)
def test_explicit_rotor_validates_quadrature(points, weights, field):
    with pytest.raises(ValueError, match=f"ExplicitRotor: {field}"):
        ExplicitRotor(points, weights)


@pytest.mark.parametrize(
    "model, kwargs, parameter",
    [
        (VerticalLineRotor, {"n": 0}, "n"),
        (HorizontalLineRotor, {"n": 0}, "n"),
        (GridRotor, {"n": 1.5}, "n"),
        (GridRotor, {"n": 4, "m": 0}, "m"),
        (GridRotor, {"n": 4, "m": True}, "m"),
        (GridRotor, {"n": 4, "m": 1.5}, "m"),
        (GridRotor, {"n": 4, "nint": 0}, "nint"),
    ],
)
def test_rotor_rejects_invalid_quadrature_counts(model, kwargs, parameter):
    with pytest.raises(ValueError, match=f"{parameter} must be a positive integer"):
        model(**kwargs)


@pytest.mark.parametrize("rotor_model", [VerticalLineRotor, HorizontalLineRotor])
def test_line_rotor_weights_match_disc_strip_areas(rotor_model):
    rotor = rotor_model(4)
    rotor.initialize(SimpleNamespace())
    edges = np.linspace(-1.0, 1.0, 5)
    areas = [
        quad(lambda z: 2 * np.sqrt(1 - z * z), a, b)[0]
        for a, b in zip(edges[:-1], edges[1:])
    ]
    np.testing.assert_allclose(
        rotor.rotor_point_weights(), np.array(areas) / np.pi, atol=1e-12
    )


@pytest.mark.parametrize("m", [None, 4])
def test_weighted_grid_uses_in_disc_centroid_for_outside_cell(m):
    rotor = GridRotor(4, m=m, nint=16)
    rotor.initialize(SimpleNamespace())
    points = rotor.design_points()[:, 1:]
    corner = -1 + (np.arange(16) + 0.5) / 32
    candidates = np.stack(np.meshgrid(corner, corner), axis=-1)
    expected = candidates[(candidates**2).sum(axis=-1) <= 1].mean(axis=0)

    np.testing.assert_allclose(points[0], expected)
    np.testing.assert_allclose(points[1], [-0.75, -0.25])
    assert np.all(np.linalg.norm(points, axis=1) <= 1.0)


def test_raw_rectangular_grid_points_follow_horizontal_then_vertical_order():
    rotor = GridRotor(2, 3, reduce=False)
    rotor.initialize(SimpleNamespace())

    expected = [[0, y, z] for y in (-0.5, 0.5) for z in (-2 / 3, 0, 2 / 3)]
    np.testing.assert_allclose(rotor.design_points(), expected)
    np.testing.assert_allclose(rotor.rotor_point_weights(), np.full(6, 1 / 6))


def test_weighted_rectangular_grid_matches_cell_midpoint_quadrature():
    n, m, nint = 6, 9, 16
    rotor = GridRotor(n, m, nint=nint)
    rotor.initialize(SimpleNamespace())

    # Sample every cell, without culling cells by their distance to the disc.
    y = (-1 + (np.arange(n * nint) + 0.5) * (2 / (n * nint))).reshape(n, nint)
    z = (-1 + (np.arange(m * nint) + 0.5) * (2 / (m * nint))).reshape(m, nint)
    hits = (y[:, :, None, None] ** 2 + z[None, None, :, :] ** 2) <= 1
    counts = hits.sum(axis=(1, 3))
    retained = counts > 0

    # Keep inside centres and move outside centres to their in-disc centroid.
    centres = np.stack(np.meshgrid(y.mean(axis=1), z.mean(axis=1), indexing="ij"), -1)
    outside = (centres**2).sum(axis=-1) > 1
    for i, j in zip(*np.nonzero(retained & outside)):
        rows, cols = np.nonzero(hits[i, :, j, :])
        centres[i, j] = y[i, rows].mean(), z[j, cols].mean()

    np.testing.assert_allclose(
        rotor.design_points()[:, 1:], centres[retained], atol=1e-15
    )
    np.testing.assert_allclose(
        rotor.rotor_point_weights(), counts[retained] / counts.sum()
    )


@pytest.mark.parametrize("name", ["grid_n3_m5", "grid_n3_m5_raw"])
def test_grid_partial_wakes_use_matching_rotor_points_and_weights(name):
    book = foxes.ModelBook()
    rotor = book.rotor_models[name]
    partial = book.partial_wakes[name]
    algo = SimpleNamespace(n_turbines=1)
    rotor.initialize(algo)
    partial.initialize(algo)

    # Compare at the same yawed turbine pose.
    mdata = MData()
    fdata = FData(
        {
            FV.YAW: np.array([[30.0]]),
            FV.D: np.array([[100.0]]),
            FV.TXYH: np.array([[[350.0, 700.0, 100.0]]]),
        },
        {
            FV.YAW: (FC.STATE, FC.TURBINE),
            FV.D: (FC.STATE, FC.TURBINE),
            FV.TXYH: (FC.STATE, FC.TURBINE, FC.XYH),
        },
    )
    points, weights = partial.get_wake_points(algo, mdata, fdata)
    np.testing.assert_array_equal(points, rotor.get_rotor_points(algo, mdata, fdata))
    np.testing.assert_array_equal(weights, rotor.rotor_point_weights())


@pytest.mark.parametrize(
    "rotor_model, offsets",
    [
        (VerticalLineRotor, [[[0, 0, -25], [0, 0, 25]], [[0, 0, -25], [0, 0, 25]]]),
        (
            HorizontalLineRotor,
            [[[0, -25, 0], [0, 25, 0]], [[25, 0, 0], [-25, 0, 0]]],
        ),
    ],
)
def test_line_rotor_geometry_follows_rotor_plane(rotor_model, offsets):
    rotor = rotor_model(2, reduce=False)
    algo = SimpleNamespace(n_turbines=1)
    rotor.initialize(algo)
    centre = np.broadcast_to([350.0, 700.0, 100.0], (2, 1, 3))
    fdata = FData(
        {
            FV.YAW: np.array([[270.0], [180.0]]),
            FV.D: np.full((2, 1), 100.0),
            FV.TXYH: centre,
        },
        {
            FV.YAW: (FC.STATE, FC.TURBINE),
            FV.D: (FC.STATE, FC.TURBINE),
            FV.TXYH: (FC.STATE, FC.TURBINE, FC.XYH),
        },
    )
    points = rotor.get_rotor_points(algo, MData(), fdata)
    np.testing.assert_allclose(
        points, centre[:, :, None, :] + np.array(offsets)[:, None]
    )
    np.testing.assert_allclose(rotor.rotor_point_weights(), [0.5, 0.5])


def test_grid_boundary_optimization_preserves_midpoint_weights_and_geometry(
    monkeypatch,
):
    n, nint = 9, 16
    rotor = GridRotor(n, nint=nint)
    farm = foxes.WindFarm()
    for x in (0.0, 500.0):
        farm.add_turbine(foxes.Turbine([x, 0], turbine_models=["DTU10MW"]), verbosity=0)
    states = foxes.input.states.SingleStateStates(ws=8.0, wd=270.0, ti=0.07, rho=1.225)
    algo = foxes.algorithms.Downwind(farm, states, wake_models=[], verbosity=0)
    algo.initialize()
    rotor.initialize(algo)

    # Compare against an unoptimized quadrature over every grid cell.
    samples = (-1 + 2 * (np.arange(n * nint) + 0.5) / (n * nint)) ** 2
    hits = (samples[:, None] + samples[None, :]) <= 1
    counts = hits.reshape(n, nint, n, nint).sum(axis=(1, 3)).ravel()
    np.testing.assert_allclose(
        rotor.rotor_point_weights(), counts[counts > 0] / counts.sum()
    )

    # Selected geometry includes a singleton turbine axis and the exact yaw.
    mdata = MData()
    fdata = FData(
        {
            FV.YAW: np.array([[270.0, 45.0]]),
            FV.D: np.array([[100.0, 120.0]]),
            FV.TXYH: np.array([[[0.0, 0.0, 100.0], [500.0, 10.0, 120.0]]]),
        },
        {
            FV.YAW: (FC.STATE, FC.TURBINE),
            FV.D: (FC.STATE, FC.TURBINE),
            FV.TXYH: (FC.STATE, FC.TURBINE, FC.XYH),
        },
    )
    points = rotor.get_rotor_points(algo, mdata, fdata)
    np.testing.assert_array_equal(
        rotor.get_rotor_points(algo, mdata, fdata, downwind_index=1), points[:, 1:2]
    )

    def unexpected_geometry(*args, **kwargs):
        pytest.fail("Regenerated rotor points despite having explicit or loaded points")

    monkeypatch.setattr(rotor, "get_rotor_points", unexpected_geometry)
    weights = rotor.rotor_point_weights()
    mdata.add(FC.ROTOR_POINTS, points, (FC.STATE, FC.TURBINE, FC.ROTOR_POINT, FC.XYH))
    for rpoints in (None, points):
        rotor.calculate(
            algo,
            mdata,
            fdata,
            rpoints=rpoints,
            rpoint_weights=weights,
            downwind_index=0,
        )
        np.testing.assert_allclose(fdata[FV.REWS][0, 0], 8.0)
