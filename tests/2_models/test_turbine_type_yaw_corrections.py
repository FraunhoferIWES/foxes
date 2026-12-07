from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.interpolate import interpn

import foxes.constants as FC
import foxes.variables as FV
from foxes.core import FData
from foxes.core.turbine_type import TurbineType
from foxes.data import PCTCURVE
from foxes.models.turbine_types import (
    FromLookupTable,
    WsRho2PCtFromTwo,
    WsTI2PCtFromTwo,
)
from foxes.models.turbine_types import _interpolation
from foxes.utils import DataBook


class _DummyTurbineType(TurbineType):
    def output_farm_vars(self, algo):
        return []

    def calculate(self, algo, mdata, fdata, st_sel):
        return {}

    def needs_rews2(self):
        return False

    def needs_rews3(self):
        return False


def test_yaw_corrections_clip_negative_projection_without_runtime_warning():
    ttype = _DummyTurbineType(
        yawm_corr_P="wind_speed",
        yawm_corr_ct="wind_speed",
        yawm_corr_p_P=1.88,
        yawm_corr_p_ct=1.0,
    )

    rews_p = np.array([10.0], dtype=float)
    rews_ct = np.array([10.0], dtype=float)
    yawm = np.array([120.0], dtype=float)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_rews_p, out_rews_ct, _, _ = ttype.get_rho_yawm_corrections(
            rews_p,
            rews_ct,
            yawm=yawm,
        )

    msgs = [str(w.message) for w in caught]
    assert not any("invalid value encountered" in m for m in msgs)
    assert out_rews_p[0] == 0.0
    assert out_rews_ct[0] == 0.0


def test_curve_corrections_keep_shared_rews_unchanged():
    """Correct each lookup independently without changing the farm speeds."""
    ttype = _DummyTurbineType(yawm_corr_p_P=3.0)
    rews = np.array([8.0, 12.0])

    power_speed, thrust_speed, _, _ = ttype.get_rho_yawm_corrections(
        rews,
        rews,
        rho=np.array([1.0, 1.331]),
        rho_ref=1.0,
        yawm=np.array([60.0, -60.0]),
    )

    np.testing.assert_array_equal(rews, [8.0, 12.0])
    np.testing.assert_allclose(power_speed, [4.0, 6.6])
    np.testing.assert_allclose(thrust_speed, np.array([8.0, 12.0]) / np.sqrt(2))


@pytest.mark.parametrize("rho_ref", [0.0, -1.0, np.nan, np.inf, np.array([1.225, 0.0])])
def test_curve_corrections_reject_invalid_reference_density(rho_ref):
    model = _DummyTurbineType()
    speed = np.array([8.0, 10.0])
    with pytest.raises(
        ValueError, match="Reference air density must be finite and positive"
    ):
        model.get_rho_yawm_corrections(
            speed, speed, rho=np.array([1.225, 1.225]), rho_ref=rho_ref
        )


@pytest.mark.parametrize("yaw", [0.0, 60.0])
def test_lookup_keeps_thrust_from_its_own_corrected_speed(monkeypatch, yaw):
    """Retain the thrust result after looking up power at a different speed."""
    model = FromLookupTable(
        pd.DataFrame({FV.REWS: [0.0, 10.0], FV.P: [0.0, 1000.0], FV.CT: [0.0, 1.0]}),
        input_vars=[FV.REWS],
        yawm_corr_p_P=3.0,
    )
    algo = SimpleNamespace(store_model_data=lambda *args, **kwargs: None)
    model.initialize(algo, verbosity=0)
    fdata = FData.from_sizes(2, 1)
    for variable, values in {
        FV.REWS: [8.0, 8.0],
        FV.YAWM: [yaw, 60.0],
        FV.P: [0.0, 900.0],
        FV.CT: [0.0, 0.9],
    }.items():
        fdata.add(variable, np.array(values)[:, None], (FC.STATE, FC.TURBINE))

    interp = xr.Dataset.interp
    interpolated = []

    def record_interp(table, *args, **kwargs):
        interpolated.append(set(table.data_vars))
        return interp(table, *args, **kwargs)

    monkeypatch.setattr(xr.Dataset, "interp", record_interp)
    out = model.calculate(algo, {}, fdata, st_sel=np.array([[True], [False]]))

    cosine = np.cos(np.deg2rad(yaw))
    np.testing.assert_allclose(out[FV.P][:, 0], [800 * cosine, 900.0])
    np.testing.assert_allclose(out[FV.CT][:, 0], [0.8 * np.sqrt(cosine), 0.9])
    assert interpolated == ([{FV.P, FV.CT}] if yaw == 0 else [{FV.P}, {FV.CT}])


def test_lookup_reads_mapped_delimited_power_column(tmp_path):
    curve = tmp_path / "curve.csv"
    curve.write_text("speed;kw;thrust\n0;0;0\n10;2500;0.7\n")
    model = FromLookupTable(
        curve.name,
        input_vars=[FV.REWS],
        varmap={FV.REWS: "speed", FV.P: "kw", FV.CT: "thrust"},
        pd_file_read_pars={"sep": ";"},
    )
    book = DataBook()
    book.add_file(PCTCURVE, str(curve))
    model.initialize(SimpleNamespace(dbook=book), verbosity=0)
    assert model.P_nominal == 2500


@pytest.mark.parametrize(
    "model_class, axis, value",
    [(WsRho2PCtFromTwo, FV.RHO, 1.225), (WsTI2PCtFromTwo, FV.TI, 0.08)],
)
def test_2d_thrust_lookup_uses_its_own_speed_and_bounds(model_class, axis, value):
    """Use the configured thrust speed and allow it beyond the power table."""
    model = model_class(
        pd.DataFrame({value: [0.0, 500.0]}, index=[0.0, 10.0]),
        pd.DataFrame({value: [0.0, 0.6]}, index=[0.0, 12.0]),
        var_ws_ct=FV.REWS2,
    )
    algo = SimpleNamespace(store_model_data=lambda *args, **kwargs: None)
    model.initialize(algo, verbosity=0)
    fdata = FData.from_sizes(3, 1)
    for variable, values in {
        FV.REWS: [8.0, 8.0, 8.0],
        FV.REWS2: [6.0, 11.0, 13.0],
        FV.YAWM: [60.0, 60.0, 0.0],
        axis: [value] * 3,
        FV.P: [0.0] * 3,
        FV.CT: [0.9] * 3,
    }.items():
        fdata.add(variable, np.array(values)[:, None], (FC.STATE, FC.TURBINE))

    out = model.calculate(algo, {}, fdata)

    np.testing.assert_allclose(
        out[FV.CT][:, 0], [0.3 / np.sqrt(2), 0.55 / np.sqrt(2), 0]
    )


@pytest.mark.parametrize(
    "model_class, axis, value",
    [(WsRho2PCtFromTwo, FV.RHO, 1.225), (WsTI2PCtFromTwo, FV.TI, 0.08)],
)
def test_2d_bounds_use_corrected_speed_and_keep_input_tables(model_class, axis, value):
    power = pd.DataFrame({str(value): [800.0, 300.0]}, index=[8, 3])
    thrust = pd.DataFrame({str(value): [0.8, 0.3]}, index=[8, 3])
    model = model_class(power, thrust, yawm_corr_p_P=3, yawm_corr_p_ct=2)
    algo = SimpleNamespace()
    model.initialize(algo)
    assert model.P_nominal == 800
    assert list(power.index) == list(thrust.index) == [8, 3]
    assert list(power.columns) == list(thrust.columns) == [str(value)]

    fdata = FData.from_sizes(5, 1)
    for variable, values in {
        FV.REWS: [4.0, 12.0, np.nan, 12.0, 12.0],
        FV.YAWM: [60.0] * 5,
        axis: [value, value, value, np.nan, value],
        FV.P: [10.0] * 5,
        FV.CT: [0.1] * 5,
    }.items():
        fdata.add(variable, np.array(values)[:, None], (FC.STATE, FC.TURBINE))
    out = model.calculate(algo, {}, fdata, st_sel=slice(0, 4))

    np.testing.assert_allclose(out[FV.P][:, 0], [0.0, 600.0, np.nan, np.nan, 10.0])
    np.testing.assert_allclose(out[FV.CT][:, 0], [0.0, 0.6, np.nan, np.nan, 0.1])


@pytest.mark.parametrize(
    "model_class, axis, grid",
    [
        (WsRho2PCtFromTwo, FV.RHO, [1.0, 1.1, 1.2, 1.3]),
        (WsTI2PCtFromTwo, FV.TI, [0.05, 0.1, 0.15, 0.2]),
    ],
)
@pytest.mark.parametrize(
    "method, constructor",
    [("cubic", "RegularGridInterpolator"), ("splinef2d", "RectBivariateSpline")],
)
def test_2d_lookup_reuses_prepared_interpolators_and_reloads(
    model_class, axis, grid, method, constructor, monkeypatch
):
    ws = np.array([2.0, 4.0, 6.0, 8.0])
    power = pd.DataFrame(100 * ws[:, None] * np.array(grid), index=ws, columns=grid)
    thrust = power / 1000
    options = {"method": method}
    model = model_class(power, thrust, interpn_pars_P=options, interpn_pars_ct=options)
    algo = SimpleNamespace()
    fdata = FData.from_sizes(1, 1)
    for variable, value in {FV.REWS: 5.0, axis: grid[1], FV.P: 0.0, FV.CT: 0.0}.items():
        fdata.add(variable, np.array([[value]]), (FC.STATE, FC.TURBINE))

    # Count preparations across repeated calls and a forced reload.
    prepare = getattr(_interpolation, constructor)
    prepared = []

    def count_preparations(*args, **kwargs):
        interp = prepare(*args, **kwargs)
        prepared.append(interp)
        return interp

    monkeypatch.setattr(_interpolation, constructor, count_preparations)
    model.initialize(algo)
    expected = 500 * grid[1]
    for _ in range(2):
        out = model.calculate(algo, {}, fdata)
        assert out[FV.P].item() == pytest.approx(expected)
        assert out[FV.CT].item() == pytest.approx(expected / 1000)
    assert len(prepared) == 2

    power.loc[:, :] *= 2
    model.initialize(algo, force=True)
    out = model.calculate(algo, {}, fdata)
    assert out[FV.P].item() == pytest.approx(2 * expected)
    assert model.P_nominal == pytest.approx(power.to_numpy().max())
    assert len(prepared) == 4


@pytest.mark.parametrize(
    "model_class, axis, value",
    [(WsRho2PCtFromTwo, FV.RHO, 1.225), (WsTI2PCtFromTwo, FV.TI, 0.08)],
)
def test_2d_linear_lookup_at_single_cell(model_class, axis, value):
    power = pd.DataFrame({value: [1000.0]}, index=[5.0])
    options = {"bounds_error": False, "fill_value": -1.0}
    model = model_class(
        power, power * 0.0008, interpn_pars_P=options, interpn_pars_ct=options
    )
    algo = SimpleNamespace()
    model.initialize(algo)
    fdata = FData.from_sizes(4, 1)
    for variable, values in {
        FV.REWS: [5.0, 5.0, 6.0, np.nan],
        axis: [value, 2 * value, value, value],
    }.items():
        fdata.add(variable, np.array(values)[:, None], (FC.STATE, FC.TURBINE))

    out = model.calculate(algo, {}, fdata)

    np.testing.assert_allclose(out[FV.P][:, 0], [1000.0, -1.0, 0.0, np.nan])
    np.testing.assert_allclose(out[FV.CT][:, 0], [0.8, -1.0, 0.0, np.nan])


def test_spline_lookup_preserves_bounds_and_fill():
    ws = np.array([2.0, 4.0, 6.0, 8.0])
    rho = np.array([1.0, 1.1, 1.2, 1.3])
    power = pd.DataFrame(ws[:, None] ** 3 * rho, index=ws, columns=rho)
    options = {"method": "splinef2d", "bounds_error": False, "fill_value": -1.0}
    model = WsRho2PCtFromTwo(
        power, power / 1000, interpn_pars_P=options, interpn_pars_ct=options
    )
    algo = SimpleNamespace()
    model.initialize(algo)
    fdata = FData.from_sizes(2, 1)
    fdata.add(FV.REWS, np.array([[5.0], [5.0]]), (FC.STATE, FC.TURBINE))
    fdata.add(FV.RHO, np.array([[1.15], [1.4]]), (FC.STATE, FC.TURBINE))

    expected = interpn(
        (ws, rho), power.to_numpy(), [[5.0, 1.15], [5.0, 1.4]], **options
    )
    np.testing.assert_allclose(model.calculate(algo, {}, fdata)[FV.P][:, 0], expected)

    options["bounds_error"] = True
    model.initialize(algo, force=True)
    with pytest.raises(ValueError, match="out of bounds in dimension 1"):
        model.calculate(algo, {}, fdata)
