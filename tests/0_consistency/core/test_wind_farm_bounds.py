from importlib import import_module

import numpy as np
import pytest

import foxes
from foxes.config.conf import Config
from foxes.utils import to_lonlat


@pytest.fixture
def farm_config(monkeypatch):
    config = Config()
    for module in ("foxes.core.wind_farm", "foxes.config", "foxes.config.conf"):
        monkeypatch.setattr(import_module(module), "config", config)
    return config


@pytest.mark.parametrize(
    ("utm_zone", "configured_zone", "longitudes", "expected_zone", "distance"),
    [
        ("from_farm", None, (5.99, 6.03), "32U", 2686),
        ("from_farm", (31, "U"), (5.99, 6.03), "31U", 2686),
        ("from_turbine_1", (31, "U"), (5.99, 6.03), "31U", 2686),
        ("from_farm", None, (179.98, -179.99), "60U", 2014),
    ],
)
def test_cross_zone_turbines_share_projection(
    farm_config, utm_zone, configured_zone, longitudes, expected_zone, distance
):
    if configured_zone is not None:
        farm_config.set_utm_zone(*configured_zone)
    lonlat = np.column_stack((longitudes, [53.0, 53.0]))
    farm = foxes.WindFarm(input_is_lonlat=True, utm_zone=utm_zone)
    for point in lonlat:
        farm.add_turbine(foxes.Turbine(point.copy()), verbosity=0)

    xy = np.stack([turbine.xy for turbine in farm.turbines])

    assert farm.utm_zone == expected_zone
    assert np.linalg.norm(xy[1] - xy[0]) == pytest.approx(distance, abs=2)
    np.testing.assert_allclose(to_lonlat(xy), lonlat, atol=2e-7, rtol=0)


def test_geographic_farm_rejects_conflicting_explicit_projection(farm_config):
    farm_config.set_utm_zone(31, "U")
    farm = foxes.WindFarm(input_is_lonlat=True, utm_zone="32U")
    farm.add_turbine(foxes.Turbine(np.array([6.03, 53.0])), verbosity=0)

    with pytest.raises(ValueError, match="differs from determined zone"):
        farm.lock(verbosity=0)


def test_xy_bounds_contain_positions_from_all_states():
    state_xy = np.array([[0.0, 5.0], [10.0, -5.0], [-3.0, 8.0]])
    static_xy = np.array([20.0, 15.0])
    farm = foxes.WindFarm()
    farm.add_turbine(foxes.Turbine(state_xy), verbosity=0)
    farm.add_turbine(foxes.Turbine(static_xy), verbosity=0)

    xy_min, xy_max = farm.get_xy_bounds(extra_space=2.0)

    all_xy = np.concatenate((state_xy, static_xy[None, :]), axis=0)
    assert np.all(all_xy >= xy_min)
    assert np.all(all_xy <= xy_max)
    np.testing.assert_array_equal(xy_min, [-5.0, -7.0])
    np.testing.assert_array_equal(xy_max, [22.0, 17.0])


def test_xy_bounds_reject_invalid_turbine_positions():
    farm = foxes.WindFarm()
    farm.add_turbine(foxes.Turbine(np.zeros((2, 3))), verbosity=0)

    with pytest.raises(ValueError, match="final dimension 2"):
        farm.get_xy_bounds()
