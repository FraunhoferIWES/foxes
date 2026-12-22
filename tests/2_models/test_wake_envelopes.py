import numpy as np
import pytest

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.core import AxialInductionModel, FData, MData, TData, WakeModel
from foxes.models.axial_induction import BetzAxialInduction, MadsenAxialInduction
from foxes.models.wake_models import GaussianWakeModel, TopHatWakeModel
from foxes.models.wake_models.single_turbine_wake_model import SingleTurbineWakeModel
from foxes.models.wake_models.wind import Bastankhah2016, TurbOParkWakeIX


def _algorithm(wake, induction, ti=0.08, *, companion=False):
    book = foxes.ModelBook()
    model = book.wake_models[wake]
    model.induction = induction
    names = [wake]
    if companion:
        names.append("IECTI2019_quadratic")
    elif isinstance(model, TurbOParkWakeIX):
        model.wake_k.ti_var = FV.AMB_TI

    farm = foxes.WindFarm()
    farm.add_turbine(foxes.Turbine([0, 0], turbine_models=["NREL5MW"]), verbosity=0)
    states = foxes.input.states.SingleStateStates(ws=8.0, wd=270.0, ti=ti)
    algo = foxes.algorithms.Downwind(
        farm, states, names, mbook=book, verbosity=0, max_wake_length_km=10.0
    )
    algo.states.initialize(algo)
    for selected in algo.wake_models.values():
        selected.initialize(algo)
    return algo, algo.wake_models[wake]


def _chunk(ct, D, ti):
    ct = np.atleast_1d(ct)
    source = {
        FV.CT: ct,
        FV.D: D,
        FV.REWS: 8.0,
        FV.WD: 270.0,
        FV.YAWM: 0.0,
        FV.TI: ti,
        FV.AMB_TI: ti,
        FV.K: 0.04,
    }
    data = {v: np.broadcast_to(a, ct.shape)[:, None] for v, a in source.items()}
    dims = dict.fromkeys(data, (FC.STATE, FC.TURBINE))
    data[FV.TXYH] = np.broadcast_to([0.0, 0.0, 90.0], (ct.size, 1, 3))
    dims[FV.TXYH] = (FC.STATE, FC.TURBINE, FC.XYH)
    return (
        MData(
            data={FC.STATE: np.arange(ct.size)},
            dims={FC.STATE: (FC.STATE,)},
            states_i0=0,
        ),
        FData(data=data, dims=dims, states_i0=0),
    )


@pytest.mark.parametrize("base", [WakeModel, SingleTurbineWakeModel])
def test_wake_model_without_envelope_raises_on_request(base):
    class NoEnvelopeWake(base):
        def waked_variables(self):
            return [FV.WS]

        def new_wake_deltas(self, algo, mdata, fdata, tdata):
            return {}

        def contribute(
            self, algo, mdata, fdata, tdata, downwind_index, wake_coos, wake_deltas
        ):
            pass

    model = NoEnvelopeWake()
    algo, _ = _algorithm("Jensen_linear_k004", "Betz")
    model.initialize(algo)
    mdata, fdata = _chunk(0.8, 100.0, 0.08)
    with pytest.raises(NotImplementedError, match=r"NoEnvelopeWake.*envelope"):
        model.get_envelope(algo, mdata, fdata)


@pytest.mark.parametrize("induction", ["Betz", "Madsen"])
@pytest.mark.parametrize("sigmas", [None, 2.5])
@pytest.mark.parametrize(
    "wake,companion",
    [
        ("Jensen_linear_k004", False),
        ("JensenTurbOPark", False),
        ("Bastankhah2014", False),
        ("IEA37Gaussian", False),
        ("Niayifar", False),
        ("Bastankhah2016_linear_k004", False),
        ("TurbOPark", False),
        ("TurbOParkIX_linear_k004_dx10", False),
        ("TurbOParkIX_linear_k004_dx10", True),
        ("CrespoHernandez_quadratic_k004", False),
        ("IECTI2019_quadratic", False),
        ("IECTI2005k_quadratic_k004", False),
    ],
)
def test_downstream_envelope_bounds_native_radius(wake, companion, induction, sigmas):
    ti = 0.08
    algo, model = _algorithm(wake, induction, ti, companion=companion)
    ct = np.array([1.01e-8, 0.04, 0.6, 0.9, 0.995])
    D = np.array([210.0, 100.0, 160.0, 80.0, 250.0])
    mdata, fdata = _chunk(ct, D, ti)
    x = D[:, None] * np.geomspace(0.005, 30, 65)
    points = algo.wake_frame.get_centreline_points(algo, mdata, fdata, 0, x)
    tdata = TData.from_points(points)
    native = np.zeros_like(x)
    n_sigma = 4.0 if sigmas is None else sigmas
    if isinstance(model, TopHatWakeModel):
        native = model.calc_wake_radius(
            algo, mdata, fdata, tdata, 0, x, np.broadcast_to(ct[:, None], x.shape)
        )
    elif isinstance(model, GaussianWakeModel):
        if isinstance(model, TurbOParkWakeIX):
            model.new_wake_deltas(algo, mdata, fdata, tdata)
        params, selected = model.calc_amplitude_sigma(algo, mdata, fdata, tdata, 0, x)
        native[selected] = n_sigma * params[FV.WS][1]
    else:
        assert isinstance(model, Bastankhah2016)
        model.calc_wakes_x_yz(
            algo, mdata, fdata, tdata, 0, x, np.zeros((*x.shape, 1, 2))
        )
        common = model.model
        cached = mdata[common.MDATA_KEY]
        near = cached[common.NEAR]
        radii = np.empty(near.shape)
        radii[near] = cached[common.R_PC] + n_sigma * cached[common.R_PC_S]
        radii[~near] = n_sigma * cached[common.SIGMA_Y_FAR]
        native[cached[common.ST_SEL]] = radii

    bounds = dict(
        ct_max=ct[-1],
        ti_max=0.85 if companion else ti,
        k_max=0.1,
        amb_ti_min=ti,
    )
    evaluate = model.get_envelope(algo, mdata, fdata, **bounds)
    radius = evaluate(x[:, None])
    if sigmas is None:
        default = model.get_envelope(algo, mdata, fdata)
        np.testing.assert_array_equal(
            model._envelope_radius(x[:, 0], D), default(x[:, :1])[:, 0]
        )
        if isinstance(model, TurbOParkWakeIX):
            np.testing.assert_allclose(
                default(400) - default(100), 4 * 0.04 * 0.5 * 300
            )
    else:
        evaluate = model.get_envelope(algo, mdata, fdata, sigmas=sigmas, **bounds)
        adjusted = evaluate(x[:, None])
        if isinstance(model, GaussianWakeModel):
            np.testing.assert_allclose(adjusted, radius * (sigmas / 4))
        elif isinstance(model, Bastankhah2016):
            # Well downstream, the far wake controls the bound, not the core.
            np.testing.assert_allclose(
                adjusted[..., -1], radius[..., -1] * (sigmas / 4)
            )
        else:
            np.testing.assert_array_equal(adjusted, radius)
        radius = adjusted
    assert np.isfinite(radius).all()
    assert np.any(native > 0)
    assert np.all(radius[:, 0] + 1e-8 >= native)
    if wake in ("Jensen_linear_k004", "IECTI2019_quadratic"):
        np.testing.assert_allclose(radius[:, 0], native)
    if wake in ("JensenTurbOPark", "TurbOPark"):
        np.testing.assert_allclose(radius[-1, 0], native[-1])
        if sigmas is None:
            explicit = model.get_envelope(algo, mdata, fdata, amb_ti_min=0.001)
            assert np.isfinite(default(x[:, None])).all()
            np.testing.assert_array_equal(default(x[:, None]), explicit(x[:, None]))
            unbounded = model.get_envelope(algo, mdata, fdata, amb_ti_min=0.0)
            np.testing.assert_array_equal(unbounded(x[:, None]), np.inf)
    np.testing.assert_array_equal(evaluate(-x[:, None]), 0)


@pytest.mark.parametrize("induction", ["Betz", "Madsen"])
@pytest.mark.parametrize(
    "wake", ["RHB", "Rathmann", "SelfSimilar", "SelfSimilar2020", "VortexSheet"]
)
def test_upstream_envelope_bounds_native_axial_deficit(wake, induction):
    algo, model = _algorithm(wake, induction)
    x = -100 * np.geomspace(0.0002, 30, 85)
    for ct in (0.04, 0.875, 1.0):
        mdata, fdata = _chunk(ct, 100.0, 0.08)
        for cutoff in (0.0001, 0.001, 0.08):
            evaluate = model.get_envelope(
                algo, mdata, fdata, ct_max=ct, deficit_fraction=cutoff
            )
            radius = evaluate(x[None, None])[0, 0]
            coos = np.zeros((1, len(x), 4, 3))
            coos[0, :, :, 0] = x[:, None]
            coos[0, :, :, 1] = radius[:, None] + [1e-5, 0.1, 5, 25]
            coos = coos.reshape(1, -1, 1, 3)
            targets = coos.copy()
            targets[..., 2] += 90
            tdata = TData.from_points(targets[:, :, 0])
            deltas = model.new_wake_deltas(algo, mdata, fdata, tdata)
            model.contribute(algo, mdata, fdata, tdata, 0, coos, deltas)
            axial = deltas[FV.UV][..., 0] if FV.UV in deltas else deltas[FV.WS]
            assert np.all(-axial / 8 <= cutoff + 1e-10)
            assert np.isfinite(radius).all()
        np.testing.assert_array_equal(evaluate(-x[None, None]), 0)

    default = model.get_envelope(algo, mdata, fdata)
    tighter_gaussian = model.get_envelope(algo, mdata, fdata, sigmas=2.5)
    np.testing.assert_array_equal(
        model._envelope_radius(x, np.full_like(x, 100.0)), default(x[None, None])[0, 0]
    )
    np.testing.assert_array_equal(
        tighter_gaussian(x[None, None]), default(x[None, None])
    )


def test_envelope_shape_farm_order_and_uncertain_growth():
    algo, model = _algorithm("Jensen_linear", "Betz")
    diameters = np.array([[90.0, 160.0], [125.0, 105.0]])
    fdata = FData(data={FV.D: diameters}, dims={FV.D: (FC.STATE, FC.TURBINE)})
    mdata = MData()
    default = model.get_envelope(algo, mdata, fdata)
    np.testing.assert_allclose(default(300), diameters / 2 + 0.3 * 300)
    unbounded = model.get_envelope(algo, mdata, fdata, k_max=np.inf)
    np.testing.assert_array_equal(unbounded(300), np.inf)
    np.testing.assert_array_equal(unbounded(-300), 0)
    bound = model.get_envelope(algo, mdata, fdata, k_max=0.12)
    x = np.broadcast_to(np.linspace(0, 500, 60).reshape(6, 10), (2, 2, 6, 10))
    x = x[..., ::2]
    np.testing.assert_allclose(bound(x), diameters[..., None, None] / 2 + 0.12 * x)
    np.testing.assert_allclose(bound(300), diameters / 2 + 36)
    assert bound(np.empty((2, 2, 0))).shape == (2, 2, 0)
    np.testing.assert_array_equal(
        model.get_envelope(algo, mdata, fdata, ct_max=0)(x), 0
    )
    with pytest.raises(ValueError, match="state-turbine shape"):
        bound(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="distances must be finite"):
        bound(np.nan)
    with pytest.raises(ValueError, match="Invalid wake envelope input bounds"):
        model.get_envelope(algo, mdata, fdata, amb_ti_min=0.2, ti_max=0.1)
    for sigmas in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="sigmas must be finite and positive"):
            model.get_envelope(algo, mdata, fdata, sigmas=sigmas)


@pytest.mark.parametrize(
    "induction", [BetzAxialInduction(ct_max=0.85), MadsenAxialInduction()]
)
def test_axial_induction_bounds_cover_the_thrust_range(induction):
    caps = np.array([0.0, 0.45, 0.9, 1.08])
    samples = caps[:, None] * np.linspace(0.0, 1.0, 51)
    np.testing.assert_array_equal(
        induction.ct2a_upper_bound(caps), np.max(induction.ct2a(samples), axis=1)
    )


def test_axial_induction_with_negative_coefficients_does_not_certify_bound():
    induction = MadsenAxialInduction(k1=0.25, k2=-0.2, k3=0.0)
    assert induction.ct2a_upper_bound() is None


class _PeakedInduction(AxialInductionModel):
    def ct2a(self, ct):
        return ct * (1 - ct)


class _BoundedPeakedInduction(_PeakedInduction):
    def ct2a_upper_bound(self, ct_max=1.0):
        return self.ct2a(np.minimum(ct_max, 0.5))


@pytest.mark.parametrize(
    "wake,x",
    [
        ("SelfSimilar", -70.0),
        ("SelfSimilar2020", -70.0),
        ("VortexSheet", -70.0),
        ("Bastankhah2014", 70.0),
    ],
)
def test_envelope_uses_bound_provided_by_axial_induction_model(wake, x):
    mdata, fdata = _chunk(1.0, 100.0, 0.08)
    algo, model = _algorithm(wake, _BoundedPeakedInduction())
    radius = model.get_envelope(algo, mdata, fdata)(x)
    peak_radius = model.get_envelope(algo, mdata, fdata, ct_max=0.6)(x)
    assert np.all(np.isfinite(radius) & (radius > 0))
    np.testing.assert_array_equal(radius, peak_radius)

    algo, model = _algorithm(wake, _PeakedInduction())
    np.testing.assert_array_equal(model.get_envelope(algo, mdata, fdata)(x), np.inf)
