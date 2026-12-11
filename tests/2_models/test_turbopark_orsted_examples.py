from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.core import TurbineType


# Reference inputs and outputs: https://github.com/OrstedRD/TurbOPark/blob/main/TurbOParkExamples.pdf
def _orsted_turbine_type() -> TurbineType:
    ws = np.arange(0.0, 26.0, 0.5)
    power = [
        0,
        0,
        0,
        0,
        5,
        15,
        37,
        73,
        122,
        183,
        259,
        357,
        477,
        622,
        791,
        988,
        1212,
        1469,
        1755,
        2009,
        2176,
        2298,
        2388,
        2447,
        2485,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        0,
    ]
    ct = [
        0,
        0,
        0,
        0,
        0.78,
        0.77,
        0.78,
        0.78,
        0.77,
        0.77,
        0.78,
        0.78,
        0.78,
        0.78,
        0.78,
        0.78,
        0.77,
        0.77,
        0.77,
        0.76,
        0.73,
        0.7,
        0.68,
        0.52,
        0.42,
        0.36,
        0.31,
        0.27,
        0.24,
        0.22,
        0.19,
        0.18,
        0.16,
        0.14,
        0.13,
        0.12,
        0.11,
        0.1,
        0.09,
        0.08,
        0.08,
        0.08,
        0.07,
        0.07,
        0.06,
        0.06,
        0.06,
        0.05,
        0.05,
        0.05,
        0.04,
        0,
    ]
    return foxes.models.turbine_types.PCtFile(
        pd.DataFrame({"ws": ws, "P": power, "ct": ct}),
        name="orsted_120m",
        D=120.0,
        H=100.0,
        P_unit="kW",
        rho=None,
    )


def _run_orsted_example_one(
    partial_wakes: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    mbook = foxes.models.ModelBook()
    turbine_type = _orsted_turbine_type()
    mbook.turbine_types[turbine_type.name] = turbine_type
    states = foxes.input.states.StatesTable(
        pd.DataFrame(
            {
                "ws": np.array([6.0, 10.0, 14.0]) * (100.0 / 90.0) ** 0.1,
                "wd": [270.0, 270.0, 270.0],
                "ti": [0.09, 0.10, 0.11],
            }
        ),
        output_vars=[FV.WS, FV.WD, FV.TI, FV.RHO],
        var2col={FV.WS: "ws", FV.WD: "wd", FV.TI: "ti"},
        fixed_vars={FV.RHO: 1.225},
    )
    farm = foxes.WindFarm()
    for x in np.arange(4) * 120.0 * 6.0:
        for y in np.arange(4) * 120.0 * 6.0:
            farm.add_turbine(
                foxes.Turbine(xy=[x, y], turbine_models=[turbine_type.name]),
                verbosity=0,
            )

    algo = foxes.algorithms.Downwind(
        farm,
        states,
        wake_models=["TurbOPark"],
        rotor_model="centre",
        partial_wakes=partial_wakes,
        ground_models={"TurbOPark": "ground_mirror"},
        mbook=mbook,
        verbosity=0,
    )
    with foxes.Engine.new("single", verbosity=0):
        farm_results = algo.calc_farm()
    return farm_results[FV.REWS].to_numpy(), farm_results[FV.P].to_numpy()


def _run_orsted_example_two(
    partial_wakes: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    ws = np.arange(27.0)
    power = [
        0,
        0,
        0,
        0,
        54,
        144,
        289,
        474,
        730,
        1050,
        1417,
        1780,
        2041,
        2199,
        2260,
        2292,
        2299,
        2300,
        2300,
        2300,
        2300,
        2300,
        2300,
        2300,
        2300,
        2300,
        0,
    ]
    ct = [
        0,
        0,
        0,
        0,
        0.94,
        0.82,
        0.76,
        0.68,
        0.86,
        0.83,
        0.77,
        0.68,
        0.66,
        0.52,
        0.47,
        0.41,
        0.38,
        0.34,
        0.27,
        0.26,
        0.23,
        0.22,
        0.22,
        0.2,
        0.16,
        0.17,
        0,
    ]
    mbook = foxes.models.ModelBook()
    turbine_type = foxes.models.turbine_types.PCtFile(
        pd.DataFrame({"ws": ws, "P": power, "ct": ct}),
        name="orsted_80m",
        D=80.0,
        H=70.0,
        P_unit="kW",
        rho=None,
    )
    large_turbine_type = _orsted_turbine_type()
    mbook.turbine_types[turbine_type.name] = turbine_type
    mbook.turbine_types[large_turbine_type.name] = large_turbine_type
    turbine_x = np.repeat(np.arange(4) * 120.0 * 6.0, 4)
    turbine_y = np.tile(np.arange(4) * 120.0 * 6.0, 4)
    hub_height = np.where(turbine_y <= 720.0, 70.0, 100.0)
    grid = np.arange(-100.0, 3001.0, 100.0)
    gradient = 1.0 + 1.0e-8 * (
        np.interp(turbine_x, grid, (grid - 5.0) ** 2)
        + np.interp(turbine_y, grid, grid**2)
    )
    speedup = gradient / (1.0 + 25.0e-8)
    ambient_ws = (
        np.array([6.0, 10.0, 14.0])[:, None]
        * (hub_height[None, :] / 90.0) ** 0.1
        * speedup[None, :]
    )
    states = foxes.input.states.TurbinePointCloud(
        xr.Dataset(
            coords={FC.STATE: np.arange(3), FC.TURBINE: np.arange(16)},
            data_vars={
                "ws": ((FC.STATE, FC.TURBINE), ambient_ws),
                "wd": ((FC.STATE, FC.TURBINE), np.full((3, 16), 270.0)),
                "ti": (
                    (FC.STATE, FC.TURBINE),
                    np.broadcast_to([0.09, 0.10, 0.11], (16, 3)).T,
                ),
            },
        ),
        output_vars=[FV.WS, FV.WD, FV.TI, FV.RHO],
        var2ncvar={FV.WS: "ws", FV.WD: "wd", FV.TI: "ti"},
        fixed_vars={FV.RHO: 1.225},
    )
    farm = foxes.WindFarm()
    for x, y in zip(turbine_x, turbine_y):
        type_name = turbine_type.name if y <= 720.0 else large_turbine_type.name
        farm.add_turbine(
            foxes.Turbine(xy=[x, y], turbine_models=[type_name]),
            verbosity=0,
        )

    algo = foxes.algorithms.Downwind(
        farm,
        states,
        wake_models=["TurbOPark"],
        rotor_model="centre",
        partial_wakes=partial_wakes,
        ground_models={"TurbOPark": "ground_mirror"},
        mbook=mbook,
        verbosity=0,
    )
    with foxes.Engine.new("single", verbosity=0):
        farm_results = algo.calc_farm()
    return farm_results[FV.REWS].to_numpy(), farm_results[FV.P].to_numpy()


@pytest.mark.parametrize("partial_wakes", [None, "gaussian"])
def test_turbopark_matches_orsted_example_one(partial_wakes: str | None) -> None:
    rews, power = _run_orsted_example_one(partial_wakes)
    expected_rews = np.array(
        [
            [6.06355050721975, 10.1059175120329, 14.1482845168461],
            [4.35804371995363, 7.37377085289107, 12.8635577397301],
            [3.82923165036237, 6.45010832482725, 12.0276667404546],
            [3.48366810406203, 5.87189558198255, 11.1721433436644],
        ]
    ).T
    expected_power = np.array(
        [
            [495.429647093727, 2201.84387293603, 2500.0],
            [165.681333834342, 938.265716039082, 2500.0],
            [105.264701735512, 607.531414199904, 2485.83000221364],
            [71.8241034924664, 446.254939675813, 2408.31291455241],
        ]
    ).T

    # The default FOXES lookup table has a different grid from Orsted's.
    rews_rtol = 1.2e-4 if partial_wakes is None else 3.0e-5
    power_rtol = 6.0e-4 if partial_wakes is None else 2.0e-4
    np.testing.assert_allclose(
        rews, np.repeat(expected_rews, 4, axis=1), rtol=rews_rtol
    )
    np.testing.assert_allclose(
        power, np.repeat(expected_power, 4, axis=1), rtol=power_rtol
    )


@pytest.mark.parametrize("partial_wakes", [None, "gaussian"])
def test_turbopark_matches_orsted_example_two(partial_wakes: str | None) -> None:
    rews, power = _run_orsted_example_two(partial_wakes)
    expected_rews = np.array(
        [
            [5.85109033776109, 9.75181722960182, 13.6525441214426],
            [5.88151599991104, 9.80252666651839, 13.7235373331257],
            [6.18942978427981, 10.315716307133, 14.4420028299862],
            [6.34659697413515, 10.5776616235586, 14.808726272982],
            [4.37635141095725, 7.29654364961552, 11.3076935877073],
            [4.40032818353454, 7.33705302203356, 11.3830017555773],
            [4.47086472757053, 7.59525983939998, 13.2633760517144],
            [4.58382519255162, 7.82537781973676, 13.7197242744724],
            [4.02595954168878, 6.71637563917382, 10.0998726719234],
            [4.04256173274396, 6.74226362206974, 10.1628921688756],
            [3.9876698995182, 6.73423047758535, 12.7262841310504],
            [4.08583652526119, 6.92565340951916, 13.2610220831519],
            [3.94419598700442, 6.48890311114917, 9.45281987051811],
            [3.95541154401606, 6.51954405608306, 9.51488521921339],
            [3.71960287825919, 6.27819606668872, 12.396373794498],
            [3.80940471146609, 6.44644338137639, 13.0445573540727],
        ]
    ).T
    expected_power = np.array(
        [
            [267.408098975358, 1325.91692326387, 2238.805191408],
            [271.8198199871, 1344.52728661225, 2243.13577732067],
            [531.934637441146, 2253.03477894046, 2500.0],
            [577.513122499193, 2311.97909224055, 2500.0],
            [87.8716269861529, 549.915174301573, 1860.30802639162],
            [90.029536518109, 560.285573640592, 1879.96345820567],
            [179.445496763605, 1030.67640805119, 2500.0],
            [195.741429267846, 1133.76926324207, 2500.0],
            [56.3363587519906, 421.529493247156, 1453.25377990821],
            [57.8305559469565, 426.318770082901, 1476.12985730185],
            [120.791650152783, 701.169901423848, 2500.0],
            [132.472056081865, 765.870852417475, 2500.0],
            [50.9865832982385, 379.447075562596, 1216.18489248015],
            [51.592223376867, 385.115650375366, 1238.96287545131],
            [94.521082069401, 557.67685933973, 2496.89121383494],
            [103.321661723677, 606.468580599153, 2500.0],
        ]
    ).T

    # The default FOXES lookup table has a different grid from Orsted's.
    rews_rtol = 1.2e-4 if partial_wakes is None else 3.0e-5
    power_rtol = 6.0e-4 if partial_wakes is None else 2.0e-4
    np.testing.assert_allclose(rews, expected_rews, rtol=rews_rtol)
    np.testing.assert_allclose(power, expected_power, rtol=power_rtol)
