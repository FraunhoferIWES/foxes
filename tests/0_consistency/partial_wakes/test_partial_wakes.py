from pathlib import Path
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

import foxes
import foxes.variables as FV
from foxes.utils.gaussian_pwakes_utils import generate_lookup_dataset


@pytest.fixture(scope="module")
def gaussian_lookup_xy_range_dataset():
    return generate_lookup_dataset(
        min_weight=1.0e-8,
        r_over_sigma_max=35.0,
        sigma_over_d_min=0.02,
        radial_resolution=0.05,
        sigma_resolution=0.05,
        sigma_spacing="log",
        n_rho=256,
        version_tag="xy-range-v1",
    )


@pytest.fixture(scope="module")
def gaussian_lookup_axiwake_dataset():
    r_axis, s_axis = foxes.utils.create_lookup_axes(
        r_over_sigma_max=28.0,
        n_r=121,
        sigma_over_d_min=0.02,
    )
    return foxes.utils.build_lookup_dataset(
        r_over_sigma=r_axis,
        sigma_over_d=s_axis,
        n_rho=256,
        version_tag="consistency-v1",
    )


@pytest.mark.parametrize(
    "partial_wakes, rotor_model, sample_radius_fraction, atol",
    [
        ("centre", "centre", 0.0, 1e-12),
        ("rotor_points", "grid4", np.sqrt(0.5), 1e-12),
        ("segregated", "centre", 0.5, 1e-12),
        ("grid4", "centre", np.sqrt(0.5), 1e-12),
        ("axiwake100", "centre", None, 2e-4),
        ("gaussian", "centre", None, 1e-10),
        ("gaussian_lookup", "centre", None, 2e-3),
        ("top_hat", "centre", 0.0, 1e-12),
    ],
)
def test_partial_wakes_match_point_reference_for_mixed_diameters(
    partial_wakes: str,
    rotor_model: str,
    sample_radius_fraction: float | None,
    atol: float,
) -> None:
    """Compare farm averaging with point wakes on the receiving rotor."""
    mbook = foxes.ModelBook()
    if partial_wakes == "segregated":
        rotor = foxes.models.rotor_models.ExplicitRotor(
            [[0, -0.5, 0], [0, 0.5, 0]], [0.5, 0.5], calc_vars=[]
        )
        mbook.partial_wakes[partial_wakes] = (
            foxes.models.partial_wakes.PartialSegregated(rotor)
        )

    distance, height = 600.0, 120.0
    source_radius, receiver_radius = 63.0, 105.0
    farm = foxes.WindFarm()
    for x, radius in ((0.0, source_radius), (distance, receiver_radius)):
        farm.add_turbine(
            foxes.Turbine([x, 0.0], ["NREL5MW"], D=2 * radius, H=height), verbosity=0
        )
    states = foxes.input.states.SingleStateStates(ws=8.0, wd=270.0, ti=0.08, rho=1.225)
    wake = "Jensen_linear_k004" if partial_wakes == "top_hat" else "Bastankhah2014"
    algo = foxes.algorithms.Downwind(
        farm,
        states,
        [wake],
        rotor_model=rotor_model,
        partial_wakes=partial_wakes,
        mbook=mbook,
        verbosity=0,
    )

    # On a centred disk, squared radius is uniform in area. The grid4 points
    # instead all have the same radius: their coordinates are (+/-0.5, +/-0.5).
    if sample_radius_fraction is None:
        nodes, weights = np.polynomial.legendre.leggauss(16)
        radii = receiver_radius * np.sqrt((nodes + 1) / 2)
        weights *= 0.5
    else:
        radii, weights = [receiver_radius * sample_radius_fraction], [1.0]
    points = np.tile([distance, 0.0, height], (len(radii), 1))
    points[:, 1] = radii

    with foxes.Engine.new("numpy", verbosity=0):
        farm_results = algo.calc_farm()
        point_ws = algo.calc_points(farm_results, points)[FV.WS].values[0]
    expected = np.dot(weights, point_ws)
    if partial_wakes == "top_hat":
        # The wake circle is entirely inside the rotor; the rest sees ambient.
        wake_radius = source_radius + 0.04 * distance
        expected = 8.0 + (expected - 8.0) * (wake_radius / receiver_radius) ** 2
    assert farm_results[FV.REWS].values[0, 1] == pytest.approx(expected, abs=atol)


def test():
    thisdir = Path(inspect.getabsfile(inspect.currentframe())).parent
    print("TESTDIR:", thisdir)

    tfile = thisdir / "NREL-5MW-D126-H90.csv"
    sfile = thisdir / "states.csv.gz"
    lfile = thisdir / "test_farm.csv"
    cases = [
        ("reference_grid400", "rotor_points", None),
        ("grid4", "rotor_points", 0.15),
        ("grid9", "rotor_points", 0.07),
        ("centre", "axiwake5", 0.03),
        ("centre", "axiwake10", 0.0081),
        ("centre", "grid9", 0.07),
        ("centre", "grid16", 0.05),
        ("centre", "grid36", 0.025),
    ]

    base_results = None
    with foxes.Engine.new("threads", chunk_size_states=100):
        for rotor, pwake, lim in cases:
            print(f"\nENTERING CASE {(rotor, pwake, lim)}\n")

            mbook = foxes.models.ModelBook()
            if lim is None:
                # Keep the grid400 reference coordinates behind these tolerances.
                grid = foxes.models.rotor_models.GridRotor(20)
                grid.initialize(SimpleNamespace())
                points = grid.design_points().copy()
                cells = np.floor((points[:, 1:] + 1.0) * grid.n / 2.0)
                points[:, 1:] = -1.0 + 2.0 * (cells + 0.5) / grid.n
                mbook.rotor_models[rotor] = foxes.models.rotor_models.ExplicitRotor(
                    points, grid.rotor_point_weights()
                )
            ttype = foxes.models.turbine_types.PCtFile(
                data_source=tfile, var_ws_ct=FV.REWS, var_ws_P=FV.REWS
            )
            mbook.turbine_types[ttype.name] = ttype

            states = foxes.input.states.StatesTable(
                data_source=sfile,
                output_vars=[FV.WS, FV.WD, FV.TI, FV.RHO],
                var2col={FV.WS: "ws", FV.WD: "wd", FV.TI: "ti"},
                fixed_vars={FV.RHO: 1.225},
            )

            farm = foxes.WindFarm()
            foxes.input.farm_layout.add_from_file(
                farm, lfile, turbine_models=[ttype.name], verbosity=1
            )

            algo = foxes.algorithms.Downwind(
                farm,
                states,
                mbook=mbook,
                rotor_model=rotor,
                wake_models=["Bastankhah025_linear_k002"],
                wake_frame="straight_mean_wd",
                partial_wakes=pwake,
                verbosity=1,
            )

            data = algo.calc_farm(outputs="farm_results_all")

            df = data.to_dataframe()[
                [FV.AMB_WD, FV.WD, FV.AMB_REWS, FV.REWS, FV.AMB_P, FV.P]
            ]

            print()
            print("TRESULTS\n")
            print(df)

            df = df.reset_index()

            if base_results is None:
                base_results = df

            else:
                print(f"CASE {(rotor, pwake, lim)}")
                delta = df - base_results
                print(delta)
                print(delta.min(), delta.max())
                chk = delta[FV.REWS].abs()
                print(f"CASE {(rotor, pwake, lim)}:", chk.max())

                assert (chk < lim).all()


if __name__ == "__main__":
    test()


@pytest.mark.parametrize(
    "xy_step",
    [
        (450.0, 0.0),
        (900.0, 45.0),
        (1260.0, 0.0),
        (1800.0, 90.0),
        (2520.0, 126.0),
    ],
    ids=[
        "x3p6d_y0",
        "x7p1d_y0p05x",
        "x10d_y0",
        "x14p3d_y0p05x",
        "x20d_y0p05x",
    ],
)
def test_gaussian_lookup_close_to_axiwake9_bastankhah2014(
    xy_step,
    gaussian_lookup_axiwake_dataset,
):
    thisdir = Path(inspect.getabsfile(inspect.currentframe())).parent
    tfile = thisdir / "NREL-5MW-D126-H90.csv"

    states = foxes.input.states.SingleStateStates(
        ws=8.0,
        wd=270.0,
        ti=0.08,
        rho=1.225,
    )

    def _calc_downstream_rews(pwake: str, mbook: foxes.models.ModelBook) -> float:
        ttype = foxes.models.turbine_types.PCtFile(
            data_source=tfile,
            var_ws_ct=FV.REWS,
            var_ws_P=FV.REWS,
        )
        mbook.turbine_types[ttype.name] = ttype

        farm = foxes.WindFarm()
        foxes.input.farm_layout.add_row(
            farm=farm,
            xy_base=[0.0, 0.0],
            xy_step=[xy_step[0], xy_step[1]],
            n_turbines=2,
            turbine_models=[ttype.name],
            H=90.0,
            verbosity=0,
        )

        algo = foxes.algorithms.Downwind(
            farm,
            states,
            mbook=mbook,
            rotor_model="centre",
            wake_models=["Bastankhah2014_linear_k004"],
            wake_frame="straight_mean_wd",
            partial_wakes=pwake,
            verbosity=0,
        )

        data = algo.calc_farm()
        return float(data[FV.REWS].to_numpy()[0, 1])

    with foxes.Engine.new("threads", chunk_size_states=1):
        mbook_axi = foxes.models.ModelBook()
        rews_axi = _calc_downstream_rews("axiwake9", mbook_axi)

        mbook_lookup = foxes.models.ModelBook()
        mbook_lookup.partial_wakes["gaussian_lookup_test"] = (
            foxes.models.partial_wakes.PartialGaussianLookup(
                lookup_data=gaussian_lookup_axiwake_dataset
            )
        )
        rews_lookup = _calc_downstream_rews("gaussian_lookup_test", mbook_lookup)

    # Best-effort match target against axiwake9 for Bastankhah2014.
    assert np.abs(rews_lookup - rews_axi) < 0.06


@pytest.mark.parametrize(
    ("x_over_d", "y_over_d"),
    [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 0.4),
        (3.0, 0.4),
        (5.0, 0.8),
        (10.0, 0.0),
        (10.0, 1.2),
        (20.0, 0.0),
        (20.0, 2.0),
    ],
)
def test_gaussian_lookup_matches_grid100_for_x_y_range(
    x_over_d,
    y_over_d,
    gaussian_lookup_xy_range_dataset,
):
    thisdir = Path(inspect.getabsfile(inspect.currentframe())).parent
    tfile = thisdir / "NREL-5MW-D126-H90.csv"
    rotor_diameter = 126.0
    xy_step = (x_over_d * rotor_diameter, y_over_d * rotor_diameter)
    states = foxes.input.states.SingleStateStates(
        ws=8.0,
        wd=270.0,
        ti=0.08,
        rho=1.225,
    )

    def _calc_downstream_rews(
        pwake: str,
        mbook: foxes.models.ModelBook,
        rotor_model: str = "centre",
    ) -> float:
        ttype = foxes.models.turbine_types.PCtFile(
            data_source=tfile,
            var_ws_ct=FV.REWS,
            var_ws_P=FV.REWS,
        )
        mbook.turbine_types[ttype.name] = ttype

        farm = foxes.WindFarm()
        foxes.input.farm_layout.add_row(
            farm=farm,
            xy_base=[0.0, 0.0],
            xy_step=[xy_step[0], xy_step[1]],
            n_turbines=2,
            turbine_models=[ttype.name],
            H=90.0,
            verbosity=0,
        )

        algo = foxes.algorithms.Downwind(
            farm,
            states,
            mbook=mbook,
            rotor_model=rotor_model,
            wake_models=["Bastankhah2014_linear_k004"],
            wake_frame="straight_mean_wd",
            partial_wakes=pwake,
            verbosity=0,
        )

        data = algo.calc_farm()
        return float(data[FV.REWS].to_numpy()[0, 1])

    with foxes.Engine.new("threads", chunk_size_states=1):
        mbook_grid100 = foxes.models.ModelBook()
        rews_grid100 = _calc_downstream_rews(
            "rotor_points",
            mbook_grid100,
            rotor_model="grid100",
        )

        mbook_lookup = foxes.models.ModelBook()
        mbook_lookup.partial_wakes["gaussian_lookup_test"] = (
            foxes.models.partial_wakes.PartialGaussianLookup(
                lookup_data=gaussian_lookup_xy_range_dataset
            )
        )
        rews_lookup = _calc_downstream_rews("gaussian_lookup_test", mbook_lookup)

        mbook_analytical = foxes.models.ModelBook()
        rews_analytical = _calc_downstream_rews("gaussian", mbook_analytical)

    err = abs(rews_lookup - rews_grid100)
    assert err < 0.12, (
        f"lookup/grid100 mismatch for x/D={x_over_d}, y/D={y_over_d}, "
        f"xy_step={xy_step}: error={err:.4f}"
    )
    np.testing.assert_allclose(rews_analytical, rews_grid100, rtol=0.0, atol=0.02)
    np.testing.assert_allclose(rews_analytical, rews_lookup, rtol=0.0, atol=0.002)
