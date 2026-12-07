from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.core import FData
from foxes.models.outputs import FarmResultsOutput
from foxes.models.turbine_types import (
    CpCtFile,
    CpCtFromTwo,
    FromLookupTable,
    PCtFile,
    PCtFromTwo,
    TBLFile,
    WsRho2PCtFromTwo,
    WsTI2PCtFromTwo,
)


def _init_model(model):
    algo = SimpleNamespace(store_model_data=lambda *args, **kwargs: None)
    model.initialize(algo=algo, verbosity=0)
    return model


def _build_fdata(ws, rho, diameter):
    shape = (1, 1)
    return FData(
        data={
            FV.REWS: np.full(shape, ws, dtype=float),
            FV.RHO: np.full(shape, rho, dtype=float),
            FV.D: np.full(shape, diameter, dtype=float),
            FV.P: np.zeros(shape, dtype=float),
            FV.CT: np.zeros(shape, dtype=float),
        },
        dims={
            FV.REWS: (FC.STATE, FC.TURBINE),
            FV.RHO: (FC.STATE, FC.TURBINE),
            FV.D: (FC.STATE, FC.TURBINE),
            FV.P: (FC.STATE, FC.TURBINE),
            FV.CT: (FC.STATE, FC.TURBINE),
        },
    )


def _dtu_10mw_curve_all():
    """Hard-coded DTU-10MW curve (ws, P[kW], ct), all points."""
    ws = np.array(
        [
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            11.0,
            12.0,
            13.0,
            14.0,
            15.0,
            16.0,
            17.0,
            18.0,
            19.0,
            20.0,
            21.0,
            22.0,
            23.0,
            24.0,
            25.0,
        ]
    )
    p_kw = np.array(
        [
            280.2,
            799.1,
            1532.7,
            2506.1,
            3730.7,
            5311.8,
            7286.5,
            9698.3,
            10639.1,
            10648.5,
            10639.3,
            10683.7,
            10642.0,
            10640.0,
            10639.9,
            10652.8,
            10646.2,
            10644.0,
            10641.2,
            10639.5,
            10643.6,
            10635.7,
        ]
    )
    ct = np.array(
        [
            0.932,
            0.919,
            0.904,
            0.858,
            0.814,
            0.814,
            0.814,
            0.814,
            0.577,
            0.419,
            0.323,
            0.259,
            0.211,
            0.175,
            0.148,
            0.126,
            0.109,
            0.095,
            0.084,
            0.074,
            0.066,
            0.059,
        ]
    )
    return ws, p_kw, ct


def test_cpctfile_matches_pctfile_power_for_equivalent_input():
    rho = 1.225
    rotor_diameter = 178.3
    area = np.pi * (rotor_diameter / 2) ** 2

    ws, p_kw, ct = _dtu_10mw_curve_all()
    cp = p_kw * FC.P_UNITS[FC.kW] / (0.5 * rho * area * ws**3)

    cpct_df = pd.DataFrame({"ws": ws, "cp": cp, "ct": ct})
    pct_df = pd.DataFrame(
        {
            "ws": ws,
            "P": p_kw,
            "ct": ct,
        }
    )

    cpct_model = _init_model(
        CpCtFile(
            data_source=cpct_df,
            col_ws="ws",
            col_cp="cp",
            col_ct="ct",
            P_nominal=10650.0,
            D=rotor_diameter,
            H=119.0,
        )
    )
    pct_model = _init_model(
        PCtFile(
            data_source=pct_df,
            col_ws="ws",
            col_P="P",
            col_ct="ct",
            D=rotor_diameter,
            H=119.0,
            P_nominal=10650.0,
        )
    )

    cpct_out = cpct_model.calculate(None, {}, _build_fdata(8.0, rho, rotor_diameter))
    pct_out = pct_model.calculate(None, {}, _build_fdata(8.0, rho, rotor_diameter))

    assert cpct_out[FV.P].item() == pytest.approx(pct_out[FV.P].item())


def test_cpctfile_matches_pctfile_power_for_different_ambient_rho():
    rho_ref = 1.225
    rho_ambient = 1.0
    rotor_diameter = 178.3
    area = np.pi * (rotor_diameter / 2) ** 2

    ws, p_kw, ct = _dtu_10mw_curve_all()
    cp = p_kw * FC.P_UNITS[FC.kW] / (0.5 * rho_ref * area * ws**3)

    cpct_df = pd.DataFrame({"ws": ws, "cp": cp, "ct": ct})
    pct_df = pd.DataFrame(
        {
            "ws": ws,
            "P": p_kw,
            "ct": ct,
        }
    )

    cpct_model = _init_model(
        CpCtFile(
            data_source=cpct_df,
            col_ws="ws",
            col_cp="cp",
            col_ct="ct",
            P_nominal=10650.0,
            D=rotor_diameter,
            H=119.0,
        )
    )
    pct_model = _init_model(
        PCtFile(
            data_source=pct_df,
            col_ws="ws",
            col_P="P",
            col_ct="ct",
            rho=rho_ref,
            rho_corr_P="factor",
            D=rotor_diameter,
            H=119.0,
            P_nominal=10650.0,
        )
    )

    cpct_out = cpct_model.calculate(
        None, {}, _build_fdata(8.0, rho_ambient, rotor_diameter)
    )
    pct_out = pct_model.calculate(
        None, {}, _build_fdata(8.0, rho_ambient, rotor_diameter)
    )

    assert cpct_out[FV.P].item() == pytest.approx(pct_out[FV.P].item())


@pytest.mark.parametrize("model_class", [PCtFile, PCtFromTwo])
def test_rated_power_uses_curve_unit_in_capacity_factor(model_class):
    curve = pd.DataFrame({"ws": [2, 10], "P": [0.0, 5.0], "ct": [0.0, 0.8]})
    sources = (
        (curve,)
        if model_class is PCtFile
        else (curve[["ws", "P"]], curve[["ws", "ct"]])
    )
    book = foxes.ModelBook()
    book.turbine_types["test"] = model_class(*sources, P_unit="MW", D=100, H=90)
    farm = foxes.WindFarm()
    farm.add_turbine(foxes.Turbine([0, 0], turbine_models=["test"]), verbosity=0)
    states = foxes.input.states.SingleStateStates(ws=10, wd=270, ti=0.08, rho=1.225)
    algo = foxes.algorithms.Downwind(
        farm, states, wake_models=[], mbook=book, verbosity=0
    )
    with foxes.Engine.new("numpy", verbosity=0):
        out = algo.calc_farm(
            outputs=FarmResultsOutput(variables=[FV.P, FV.CAP, FV.CAPF])
        )

    assert out[FV.P].item() == out[FV.CAP].item() == 5.0
    assert out[FV.CAPF].item() == 1.0


@pytest.mark.parametrize("model_class", [CpCtFile, CpCtFromTwo])
def test_cp_rated_power_and_diameter_override(model_class):
    data = pd.DataFrame({"ws": [4, 12], "cp": [0.4, 0.3], "ct": [0.0, 0.8]})
    sources = (
        (data,) if model_class is CpCtFile else (data[["ws", "cp"]], data[["ws", "ct"]])
    )
    model = _init_model(model_class(*sources, D=100, rho=1.225))

    expected_power = 0.5 * 1.225 * np.pi * 50**2 * 0.3 * 12**3 / 1000
    assert model.P_nominal == pytest.approx(expected_power)
    out = model.calculate(None, {}, _build_fdata(12.0, 1.225, diameter=200))
    assert out[FV.P].item() == pytest.approx(4 * expected_power)


@pytest.mark.parametrize("model_class", [CpCtFile, CpCtFromTwo])
def test_cp_rated_power_includes_interior_peak(model_class):
    curve = pd.DataFrame({"ws": [5, 10], "cp": [0.4, 0.0], "ct": [0.8, 0.0]})
    sources = (curve,) if model_class is CpCtFile else (curve, curve)
    model = _init_model(model_class(*sources, D=100, rho=1.225, P_unit=FC.MW))

    # Linear Cp falls to zero at 10 m/s, so power peaks at 7.5 m/s.
    expected = 0.5 * 1.225 * np.pi * 50**2 * 0.2 * 7.5**3 / FC.P_UNITS[FC.MW]
    out = model.calculate(None, {}, _build_fdata(7.5, 1.225, 100))
    assert out[FV.P].item() == pytest.approx(expected)
    assert model.P_nominal == pytest.approx(expected)


@pytest.mark.parametrize("model_class", [PCtFile, PCtFromTwo])
@pytest.mark.parametrize("first_power, expected", [(50, 500e3), (50e3, 50e3)])
def test_power_cutin_smoothing_is_independent_of_power_unit(
    model_class, first_power, expected
):
    for unit in (FC.W, FC.kW, FC.MW):
        curve = pd.DataFrame(
            {
                "ws": [5, 10],
                "P": np.array([first_power, 1e6]) / FC.P_UNITS[unit],
                "ct": [0.8, 0.6],
            }
        )
        sources = (curve,) if model_class is PCtFile else (curve, curve)
        model = _init_model(model_class(*sources, P_unit=unit))
        model.modify_cutin(modify_ct=False, modify_P=True, steps=4, b=0.5)
        out = model.calculate(None, {}, _build_fdata(5.0, 1.225, 100))
        assert out[FV.P].item() * FC.P_UNITS[unit] == pytest.approx(expected)


@pytest.mark.parametrize("model_class", [PCtFile, PCtFromTwo, CpCtFile, CpCtFromTwo])
def test_cutin_smoothing_only_changes_selected_curves(model_class):
    power_var = "cp" if model_class in (CpCtFile, CpCtFromTwo) else "P"
    data = pd.DataFrame(
        {"ws": [2, 5, 10], power_var: [0.0, 0.4, 0.3], "ct": [0.2, 0.8, 0.6]}
    )
    sources = (
        (data,)
        if model_class in (PCtFile, CpCtFile)
        else (data[["ws", power_var]], data[["ws", "ct"]])
    )
    model = _init_model(model_class(*sources, D=100))

    model.modify_cutin(modify_ct=False, modify_P=True, steps=4, a=0.5, b=0.5)
    out = model.calculate(None, {}, _build_fdata(2.0, 1.225, 100))
    assert out[FV.CT].item() == 0.2
    assert out[FV.P].item() > 0.0

    data["ct"] = 0.0
    sources = (
        (data,) if len(sources) == 1 else (data[["ws", power_var]], data[["ws", "ct"]])
    )
    model = _init_model(model_class(*sources, D=100))
    model.modify_cutin(modify_ct=True, modify_P=True, steps=4)
    out = model.calculate(None, {}, _build_fdata(2.0, 1.225, 100))
    assert out[FV.CT].item() == 0.0
    assert out[FV.P].item() > 0.0


@pytest.mark.parametrize(
    "model_class", [PCtFromTwo, CpCtFromTwo, WsRho2PCtFromTwo, WsTI2PCtFromTwo]
)
def test_two_curve_sources_accept_mixed_inputs_and_explicit_metadata(
    model_class, tmp_path
):
    power_file = tmp_path / "Demo-5MW-D100-H90-P.csv"
    thrust_file = tmp_path / "Demo-5MW-D100-H90-ct.csv"
    axis = {WsRho2PCtFromTwo: 1.225, WsTI2PCtFromTwo: 0.08}.get(model_class)
    if axis is None:
        power_var = "cp" if model_class is CpCtFromTwo else "P"
        power = pd.DataFrame({"ws": [2, 10], power_var: [0.0, 0.4]})
        thrust = pd.DataFrame({"ws": [2, 10], "ct": [0.0, 0.8]})
    else:
        power = pd.DataFrame({axis: [0.0, 5.0]}, index=[2, 10])
        thrust = pd.DataFrame({axis: [0.0, 0.8]}, index=[2, 10])
    power.to_csv(power_file, index=axis is not None)
    thrust.to_csv(thrust_file, index=axis is not None)

    for sources in (
        (power_file, thrust_file),
        (power_file, thrust),
        (power, thrust_file),
    ):
        model = _init_model(model_class(*sources, D=120, P_unit="MW", P_nominal=6))
        assert (model.D, model.H, model.P_unit, model.P_nominal) == (120, 90, "MW", 6)
    assert _init_model(model_class(power, thrust_file, P_unit="MW")).P_nominal == 5


def test_tbl_reads_whitespace_and_rejects_shifted_columns(tmp_path):
    path = tmp_path / "test.tbl"
    path.write_text("45\n90 126 0.03 5\n3  \t0.80  100\n6  0.82 \t1200\n")
    model = _init_model(TBLFile(path))
    out = model.calculate(None, {}, _build_fdata(3.0, 1.225, 126))
    assert (out[FV.P].item(), out[FV.CT].item()) == pytest.approx((100, 0.8))
    override = _init_model(TBLFile(path, D=120, H=110, P_nominal=1500))
    assert (override.D, override.H, override.P_nominal) == (120, 110, 1500)

    path.write_text("45\n90 126 0.03 5\n3 0.8 100 1\n")
    with pytest.raises(ValueError, match="three finite curve columns"):
        TBLFile(path)


def test_tbl_reload_rereads_curve_and_header_rating(tmp_path):
    path = tmp_path / "test-9MW.tbl"
    path.write_text("2\n90 126 0.03 1\n3 0.8 100\n6 0.6 900\n")
    model = TBLFile(path)
    assert (model.D, model.H, model.P_nominal) == (126, 90, 1000)
    algo = SimpleNamespace()
    model.initialize(algo)

    path.write_text("2\n90 126 0.03 2\n3 0.8 200\n6 0.4 1800\n")
    model.initialize(algo, force=True)
    out = model.calculate(algo, {}, _build_fdata(6.0, 1.225, 126))
    assert (out[FV.P].item(), out[FV.CT].item()) == pytest.approx((1800, 0.4))
    assert model.P_nominal == 2000


@pytest.mark.parametrize("model_class", [PCtFile, PCtFromTwo, CpCtFile, CpCtFromTwo])
def test_curve_rejects_duplicate_wind_speed(model_class):
    data = pd.DataFrame(
        {"ws": [5, 5], "cp": [0.4, 0.3], "P": [100, 900], "ct": [0.6, 0.8]}
    )
    sources = (
        (data,)
        if model_class in (PCtFile, CpCtFile)
        else (data[["ws", "P", "cp"]], data[["ws", "ct"]])
    )
    with pytest.raises(ValueError, match="Duplicate wind speeds"):
        _init_model(model_class(*sources))


@pytest.mark.parametrize("name", ["Farm-Horizontal.csv", "Farm--2025.csv"])
def test_curve_filename_can_contain_nonmetadata_tokens(name, tmp_path):
    path = tmp_path / name
    path.write_text("ws,P,ct\n5,100,0.8\n10,500,0.6\n")
    model = _init_model(PCtFile(path, D=100, H=90))
    assert model.name == path.stem
    assert model.P_nominal == 500


def test_two_curve_files_need_no_common_name(tmp_path):
    power = tmp_path / "power-D100.csv"
    thrust = tmp_path / "thrust-D120.csv"
    power.write_text("ws,P\n5,100\n10,500\n")
    thrust.write_text("ws,ct\n5,0.8\n10,0.6\n")
    with pytest.raises(ValueError, match="Conflicting 'D'"):
        PCtFromTwo(power, thrust)
    model = _init_model(PCtFromTwo(power, thrust, D=110, H=90))
    assert (model.name, model.D, model.P_nominal) == ("power", 110, 500)


@pytest.mark.parametrize("model_class", [CpCtFile, CpCtFromTwo])
@pytest.mark.parametrize("option", ["rho_corr_P", "rho_corr_ct"])
def test_cp_curves_reject_an_additional_density_correction(model_class, option):
    curve = pd.DataFrame({"ws": [5, 10], "cp": [0.4, 0.3], "ct": [0.8, 0.6]})
    sources = (curve,) if model_class is CpCtFile else (curve, curve)
    with pytest.raises(ValueError, match=f"does not support '{option}'"):
        model_class(*sources, **{option: "factor"})


@pytest.mark.parametrize("model_class", [CpCtFile, CpCtFromTwo])
def test_cp_curves_reject_invalid_reference_density(model_class):
    curve = pd.DataFrame({"ws": [5, 10], "cp": [0.4, 0.3], "ct": [0.8, 0.6]})
    sources = (curve,) if model_class is CpCtFile else (curve, curve)
    with pytest.raises(
        ValueError, match="Reference air density must be finite and positive"
    ):
        model_class(*sources, D=100, rho=0.0)


@pytest.mark.parametrize("model_class", [PCtFile, CpCtFile, FromLookupTable])
@pytest.mark.parametrize("nominal", [None, 1500.0, "pin_inferred"])
def test_curve_reload_refreshes_outputs_and_only_inferred_rating(model_class, nominal):
    override = nominal if isinstance(nominal, float) else None
    if model_class is FromLookupTable:
        power_column = FV.P
        curve = pd.DataFrame({FV.REWS: [5, 10], FV.P: [0, 1000.0], FV.CT: [0.8, 0.6]})
        model = model_class(curve, [FV.REWS], P_nominal=override)
    else:
        power_column = "cp" if model_class is CpCtFile else "P"
        power = 0.3 if model_class is CpCtFile else 1000.0
        curve = pd.DataFrame(
            {"ws": [5, 10], power_column: [0, power], "ct": [0.8, 0.6]}
        )
        model = model_class(curve, D=100, rho=1.225, P_nominal=override)
    algo = SimpleNamespace()
    model.initialize(algo)
    fdata = _build_fdata(10.0, 1.225, 100)
    before = model.calculate(algo, {}, fdata)[FV.P].item()
    if nominal == "pin_inferred":
        override = model.P_nominal
        model.P_nominal = override

    curve[power_column] *= 2
    model.initialize(algo, force=True)
    after = model.calculate(algo, {}, fdata)[FV.P].item()
    assert after == pytest.approx(2 * before)
    assert model.P_nominal == pytest.approx(after if override is None else override)

    model.P_nominal = None
    model.initialize(algo, force=True)
    assert model.P_nominal == pytest.approx(after)


@pytest.mark.parametrize(
    "model_class",
    [PCtFromTwo, CpCtFile, CpCtFromTwo, WsRho2PCtFromTwo, WsTI2PCtFromTwo],
)
def test_curve_can_finalize_twice_and_reinitialize(model_class):
    curve = pd.DataFrame(
        {"ws": [5, 10], "cp": [0.4, 0.3], "P": [100, 900], "ct": [0.8, 0.6]}
    )
    if model_class in (WsRho2PCtFromTwo, WsTI2PCtFromTwo):
        axis = 1.225 if model_class is WsRho2PCtFromTwo else 0.08
        sources = tuple(
            pd.DataFrame({axis: curve[v].to_numpy()}, index=curve["ws"])
            for v in ("P", "ct")
        )
    else:
        sources = (curve,) if model_class is CpCtFile else (curve, curve)
    options = {"rho": 1.225} if model_class in (CpCtFile, CpCtFromTwo) else {}
    model = model_class(*sources, D=100, **options)
    algo = SimpleNamespace()
    model.initialize(algo)
    model.finalize(algo)
    model.finalize(algo)
    model.initialize(algo)

    fdata = _build_fdata(10.0, 1.225, 100)
    fdata.add(FV.TI, np.array([[0.08]]), (FC.STATE, FC.TURBINE))
    out = model.calculate(algo, {}, fdata)
    assert out[FV.P].item() == pytest.approx(model.P_nominal)


def main():
    test_cpctfile_matches_pctfile_power_for_equivalent_input()
    test_cpctfile_matches_pctfile_power_for_different_ambient_rho()


if __name__ == "__main__":
    main()
