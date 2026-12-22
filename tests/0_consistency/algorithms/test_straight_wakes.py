import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.core import FData, MData, TurbineModel, WakeFrame
from foxes.models.ground_models.no_ground import NoGround
from foxes.models.wake_frames import StraightMeanWD
from foxes.models.wake_frames import straight as straight_module
from foxes.utils import uv2wd, wd2uv


JENSEN = "Jensen_linear_k004"
GAUSSIAN = "Bastankhah2014"
ROWS = [1100, 3000, 5000]
STAGGERED = [
    (1550, 50),
    (30, 1800),
    (750, 4000),
    (0, 0),
    (1500, 6200),
    (900, 1800),
    (0, 4050),
    (700, 0),
    (50, 6200),
    (1720, 1810),
    (1560, 3970),
    (770, 6240),
]


class _OpposingRows(foxes.input.states.StatesTable):
    def calculate(self, algo, mdata, fdata, tdata):
        result = super().calculate(algo, mdata, fdata, tdata)
        x, y, _ = np.moveaxis(tdata[FC.TARGETS], -1, 0)
        row = np.digitize(y, ROWS)
        result[FV.WD] = (result[FV.WD] + 180 * (row % 2) + 2 * np.sin(x / 300)) % 360
        return result


class _ReferenceRowOrder(StraightMeanWD):
    def calc_order(self, algo, mdata, fdata):
        x, y, _ = np.moveaxis(fdata[FV.TXYH], -1, 0)
        east = fdata[FV.WD] > 180
        return np.lexsort((np.where(east, x, -x), np.digitize(y, ROWS)), axis=1)


def _farm_algo(
    positions,
    wake,
    directions,
    *,
    state_type=None,
    frame="straight",
    mbook=None,
    algorithm=foxes.algorithms.Downwind,
    **kw,
):
    farm = foxes.WindFarm()
    for i, xy in enumerate(positions):
        farm.add_turbine(
            foxes.Turbine(xy, H=85 + 7 * (i % 3), turbine_models=["NREL5MW"]),
            verbosity=0,
        )
    wind = pd.DataFrame(
        {FV.WS: 8.0, FV.WD: list(directions), FV.TI: 0.08, FV.RHO: 1.225},
        index=[f"s{i}" for i in range(len(directions))],
    )
    cls = foxes.input.states.StatesTable if state_type is None else state_type
    states = cls(wind, output_vars=list(wind))
    book = foxes.ModelBook() if mbook is None else mbook
    book.wake_frames["row_reference"] = _ReferenceRowOrder()
    return algorithm(
        farm, states, [wake], mbook=book, wake_frame=frame, verbosity=0, **kw
    )


def _farm_run(*args, **kwargs):
    return _farm_algo(*args, **kwargs).calc_farm(outputs="farm_results_all")


@pytest.mark.parametrize(
    "permutation, block, backend, chunk",
    [
        ([0, 1, 2], 1, "numpy", 2),
        ([2, 0, 1], 100, "process", 1),
        ([1, 2, 0], 2, "mpi", 1),
    ],
)
@pytest.mark.parametrize("frame", ["straight", "streamlines"])
def test_dependency_order_keeps_rotor_overlap_across_input_orders(
    permutation, block, backend, chunk, frame
):
    engine_options = {}
    if backend == "mpi":
        if os.environ.get("FOXES_TEST_CLUSTER_ENGINES") != "1":
            pytest.skip("Set FOXES_TEST_CLUSTER_ENGINES=1 to test the MPI runtime")
        pytest.importorskip("mpi4py.futures")
        # Spawned ranks need to import the synthetic states class by module name.
        engine_options["pool_args"] = {"path": [str(Path(__file__).resolve().parent)]}

    positions = [(0.0, 0.0), (500.0, 105.0), (250.0, 1800.0)]
    options = dict(
        state_type=_OpposingRows, partial_wakes="top_hat", max_wake_length_km=1.0
    )
    reference = _farm_algo(
        positions,
        JENSEN,
        [270, 90],
        frame="straight_mean_wd" if frame == "straight" else "streamlines_100",
        **options,
    )
    # These two rows are disconnected; only A/B can affect each other.
    reference.wake_frame.calc_order = lambda *args: np.array(
        [[0, 1, 2], [1, 0, 2]], dtype=np.intp
    )
    reference.wake_frame.get_farm_wake_targets = lambda *args: {}
    actual = _farm_algo(
        [positions[i] for i in permutation],
        JENSEN,
        [270, 90],
        frame="straight" if frame == "straight" else f"streamlines_100_c{block}",
        **options,
    )
    for algo in (reference, actual):
        for turbine in algo.farm.turbines:
            turbine.H = 90.0
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        expected = reference.calc_farm()
    with foxes.Engine.new(
        backend, n_procs=3, chunk_size_states=chunk, verbosity=0, **engine_options
    ):
        result = actual.calc_farm()

    assert expected[FV.REWS].values[0, 1] < expected[FV.AMB_REWS].values[0, 1]
    assert expected[FV.REWS].values[1, 0] < expected[FV.AMB_REWS].values[1, 0]
    for variable in (FV.REWS, FV.P):
        np.testing.assert_allclose(
            result[variable].values[:, np.argsort(permutation)], expected[variable]
        )


def test_streamline_order_reports_cyclic_wake_dependencies():
    # The first two rotors form a cycle; the third is blocked but not cyclic.
    algo = _farm_algo(
        [(0.0, 1050.0), (500.0, 1150.0), (900.0, 1050.0)],
        JENSEN,
        [270],
        frame="streamlines_100",
        state_type=_OpposingRows,
        partial_wakes="top_hat",
        max_wake_length_km=1.0,
    )
    with (
        foxes.Engine.new("numpy", verbosity=0),
        pytest.raises(
            ValueError, match=r"Cyclic wake dependencies.*s0.*cycles: \[0, 1\]"
        ),
    ):
        algo.calc_farm()


def test_streamline_does_not_order_inactive_near_zero_wakes():
    # Both projections are positive (~8.7e-11 m) but below Jensen's start.
    with foxes.Engine.new("numpy", verbosity=0):
        result = _farm_run(
            [(0.0, 1075.0), (0.0, 1125.0)],
            JENSEN,
            [269.9999999999],
            frame="streamlines_100",
            state_type=_OpposingRows,
            partial_wakes="top_hat",
            max_wake_length_km=1.0,
        )
    np.testing.assert_array_equal(result[FV.REWS], [[8.0, 8.0]])


def test_streamline_order_repairs_mean_wind_order_for_opposing_rows():
    # Three west-flow turbines make the westward candidate order wrong for A/B.
    algo = _farm_algo(
        [(0.0, 0.0), (500.0, 0.0), (0.0, 1800.0), (500.0, 1800.0), (1200.0, 1800.0)],
        JENSEN,
        [270],
        frame="streamlines_100",
        state_type=_OpposingRows,
        max_wake_length_km=1.0,
    )
    with foxes.Engine.new("numpy", verbosity=0):
        result = algo.calc_farm(outputs="farm_results_all")

    rank = np.argsort(result[FV.ORDER].values[0])
    assert rank[0] < rank[1]
    assert rank[4] < rank[3] < rank[2]
    assert np.all(result[FV.REWS].values[0, [1, 2, 3]] < 8.0)


def test_streamline_contours_keep_gaussian_wakes_after_permutation():
    # Each state has an opposite dependency in the lower row.
    xy = [(0.0, 0.0), (500.0, 0.0), (250.0, 1800.0)]
    options = dict(state_type=_OpposingRows, max_wake_length_km=1.0)
    reference = _farm_algo(
        xy,
        GAUSSIAN,
        [270, 90],
        frame="streamlines_100_unclipped",
        algorithm=foxes.algorithms.Iterative,
        **options,
    )
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        expected = reference.calc_farm()
        joined = _farm_run(xy, GAUSSIAN, [270, 90], frame="streamlines_100", **options)

    # Process workers handle independent states and a different segment block size.
    permutation = [2, 1, 0]
    with foxes.Engine.new("process", n_procs=2, chunk_size_states=1, verbosity=0):
        split = _farm_run(
            [xy[i] for i in permutation],
            GAUSSIAN,
            [270, 90],
            frame="streamlines_100_c2",
            **options,
        )
    assert expected[FV.REWS].values[0, 1] < 7.9
    assert expected[FV.REWS].values[1, 0] < 7.9
    for var in (FV.REWS, FV.CT, FV.P):
        np.testing.assert_allclose(joined[var], expected[var], atol=1e-12)
        np.testing.assert_allclose(
            split[var].values[:, np.argsort(permutation)], expected[var], atol=1e-12
        )


@pytest.mark.parametrize(
    "algorithm", [foxes.algorithms.Downwind, foxes.algorithms.Iterative]
)
def test_streamline_contour_masks_farm_tails_but_not_points(algorithm):
    # The receiver is inside the contour in state zero, outside it in state one.
    args = ([(0.0, 0.0), (500.0, 280.0)], GAUSSIAN, [241, 270])
    options = dict(
        partial_wakes="centre",
        max_wake_length_km=1.0,
        algorithm=algorithm,
    )
    algo = _farm_algo(*args, frame="streamlines_100", **options)
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        farm = algo.calc_farm()
        point = algo.calc_points(farm, np.array([[500.0, 280.0, 92.0]]))
        unpruned = _farm_run(
            *args,
            frame="streamlines_100_unclipped",
            **{**options, "algorithm": foxes.algorithms.Iterative},
        )
    with foxes.Engine.new("numpy", chunk_size_states=1, verbosity=0):
        split = algo.calc_farm()

    assert farm[FV.REWS].values[0, 1] < 7.9
    assert farm[FV.REWS].values[1, 1] == pytest.approx(8.0, abs=1e-12)
    assert 1e-8 < 8.0 - point[FV.WS].values[1, 0] < 1e-5
    np.testing.assert_allclose(
        unpruned[FV.REWS].values[:, 1], point[FV.WS].values[:, 0], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(split[FV.REWS], farm[FV.REWS], rtol=0, atol=1e-12)


def test_streamline_envelope_uses_bent_path():
    class RightTurn(foxes.input.states.StatesTable):
        def calculate(self, algo, mdata, fdata, tdata):
            result = super().calculate(algo, mdata, fdata, tdata)
            result[FV.WD] = np.where(tdata[FC.TARGETS][..., 0] < 99.0, 270.0, 180.0)
            return result

    # The hub tangent misses by 250 m, but the wake bends through the receiver.
    with foxes.Engine.new("numpy", verbosity=0):
        result = _farm_run(
            [(100.0, 250.0), (0.0, 0.0)],
            GAUSSIAN,
            [270],
            state_type=RightTurn,
            frame="streamlines_100",
            partial_wakes="centre",
            max_wake_length_km=0.4,
        )
    np.testing.assert_array_equal(result[FV.ORDER], [[1, 0]])
    assert result[FV.REWS].values[0, 0] < 7.9


def test_streamline_contour_rejects_non_hub_sampling():
    algo = _farm_algo(
        [(0.0, 0.0), (500.0, 0.0)],
        GAUSSIAN,
        [270],
        frame="streamlines_100",
        partial_wakes="grid9",
        max_wake_length_km=1.0,
    )
    with (
        foxes.Engine.new("numpy", verbosity=0),
        pytest.raises(ValueError, match="hub-based"),
    ):
        algo.calc_farm()


@pytest.mark.parametrize(
    "algorithm", [foxes.algorithms.Downwind, foxes.algorithms.Iterative]
)
def test_streamline_sweep_projects_only_sparse_hits(algorithm, monkeypatch):
    n_rows = 12
    xy = [(x, i * 2500.0) for i in range(n_rows) for x in (0.0, 300.0, 600.0)]
    algo = _farm_algo(
        xy,
        JENSEN,
        [270, 90],
        frame="streamlines_100",
        partial_wakes="centre",
        max_wake_length_km=1.0,
        algorithm=algorithm,
    )
    project = algo.wake_frame._project
    get_wake_coos = algo.wake_frame.get_wake_coos
    n_projected = 0
    n_slots = 0
    n_hits = 0

    def record(points, paths, **kwargs):
        nonlocal n_projected
        n_projected += points.shape[0] * points.shape[1]
        return project(points, paths, **kwargs)

    def record_sweep(algo, mdata, fdata, tdata, downwind_index=None):
        nonlocal n_slots, n_hits
        mask = tdata[FC.FARM_WAKE_HITS]
        n_slots += mask.size
        n_hits += np.count_nonzero(mask)
        with monkeypatch.context() as patch:
            patch.setattr(algo.wake_frame, "_project", record)
            return get_wake_coos(algo, mdata, fdata, tdata, downwind_index)

    monkeypatch.setattr(algo.wake_frame, "get_wake_coos", record_sweep)
    with foxes.Engine.new("numpy", verbosity=0):
        result = algo.calc_farm()
    assert np.all(result[FV.REWS].values[0, 2::3] < 7.9)
    assert np.all(result[FV.REWS].values[1, 0::3] < 7.9)
    assert n_projected == n_hits >= 2 * n_rows * 3
    assert n_slots <= 2 * n_projected


def test_streamline_ordering_screens_long_narrow_wakes(monkeypatch):
    side = 16
    xy = [(250.0 * x, 250.0 * y) for y in range(side) for x in range(side)]
    algo = _farm_algo(
        xy,
        "Jensen_linear_k0",
        [270],
        frame="streamlines_200",
        partial_wakes="centre",
        max_wake_length_km=20.0,
    )
    frame = algo.wake_frame
    project = frame._project
    state_hits = frame._state_hits
    n_candidates = 0

    def count(points, paths, **kwargs):
        nonlocal n_candidates
        n_candidates += points.shape[1]
        return project(points, paths, **kwargs)

    def count_ordering(*args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(frame, "_project", count)
            return state_hits(*args, **kwargs)

    monkeypatch.setattr(frame, "_state_hits", count_ordering)
    with foxes.Engine.new("numpy", verbosity=0):
        waked = algo.calc_farm()[FV.REWS]
        reference = _farm_run(
            xy,
            "Jensen_linear_k0",
            [270],
            partial_wakes="centre",
            max_wake_length_km=20.0,
        )[FV.REWS]
    np.testing.assert_allclose(waked, reference, rtol=0, atol=1e-12)
    n_hits = side * side * (side - 1) // 2
    assert n_hits <= n_candidates <= 2 * n_hits


def test_streamline_unclipped_requires_iterative_without_certified_support():
    xy = [(0.0, 0.0), (500.0, 0.0), (250.0, 1800.0)]
    options = dict(
        state_type=_OpposingRows,
        frame="streamlines_100_unclipped",
        partial_wakes="centre",
        max_wake_length_km=1.0,
    )
    with foxes.Engine.new("numpy", verbosity=0):
        with pytest.raises(ValueError, match="Use the Iterative solver"):
            _farm_run(xy, GAUSSIAN, [270], **options)
        options["algorithm"] = foxes.algorithms.Iterative
        forward = _farm_run(xy, GAUSSIAN, [270], **options)
        reverse = _farm_run(xy[::-1], GAUSSIAN, [270], **options)
    assert forward[FV.REWS].values[0, 1] < 7.9
    np.testing.assert_allclose(forward[FV.REWS], reverse[FV.REWS].values[:, ::-1])


@pytest.mark.parametrize("backend", ["process", "mpi"])
def test_streamline_point_chunks_use_their_own_geometry(backend):
    engine_options = {}
    if backend == "mpi":
        if os.environ.get("FOXES_TEST_CLUSTER_ENGINES") != "1":
            pytest.skip("Set FOXES_TEST_CLUSTER_ENGINES=1 to test the MPI runtime")
        pytest.importorskip("mpi4py.futures")
        engine_options["pool_args"] = {"path": [str(Path(__file__).resolve().parent)]}

    options = dict(
        frame="streamlines_100", partial_wakes="centre", max_wake_length_km=1.0
    )
    shifted = [(0.0, 300.0), (500.0, 300.0)]
    directions = [270, 90, 280]
    points = np.array([[200.0, 300.0, 90.0], [300.0, 300.0, 92.0]])
    algo = _farm_algo(shifted, JENSEN, directions, **options)
    other = _farm_algo([(0.0, 0.0), (500.0, 0.0)], JENSEN, directions, **options)
    fresh = _farm_algo(shifted, JENSEN, directions, **options)
    with foxes.Engine.new(
        backend, n_procs=2, chunk_size_states=2, verbosity=0, **engine_options
    ):
        farm = algo.calc_farm()
        other.calc_farm()
    assert all(
        algo.wake_frame.WPOINTS not in chunk for chunk in algo.chunk_store.values()
    )
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        expected = algo.calc_points(farm, points)[FV.WS]
        np.testing.assert_allclose(other.calc_points(farm, points)[FV.WS], expected)
    with foxes.Engine.new(
        backend,
        n_procs=2,
        chunk_size_states=1,
        chunk_size_points=1,
        verbosity=0,
        **engine_options,
    ):
        np.testing.assert_allclose(fresh.calc_points(farm, points)[FV.WS], expected)
    assert np.all(expected.values[0] < 7.0)


@pytest.mark.parametrize(
    "algorithm", [foxes.algorithms.Downwind, foxes.algorithms.Iterative]
)
def test_streamline_rejects_controller_driven_hubs(algorithm):
    class MoveHub(TurbineModel):
        def output_farm_vars(self, algo):
            return [FV.TXYH]

        def calculate(self, algo, mdata, fdata, st_sel):
            fdata[FV.TXYH][..., 1][st_sel] = 0.0
            return {FV.TXYH: fdata[FV.TXYH]}

    algo = _farm_algo(
        [(0.0, 300.0), (500.0, 0.0)],
        JENSEN,
        [270],
        frame="streamlines_100_unclipped",
        partial_wakes="centre",
        max_wake_length_km=1.0,
        algorithm=algorithm,
    )
    algo.mbook.turbine_models["move_hub"] = MoveHub()
    algo.farm.turbines[0].insert_model(0, "move_hub")
    with (
        foxes.Engine.new("numpy", verbosity=0),
        pytest.raises(ValueError, match="Controller-driven hub motion"),
    ):
        algo.calc_farm()


@pytest.mark.parametrize(
    "step, length, wd",
    [(100, 500.0, float(uv2wd(np.array([[300.0, 400.0]]))[0])), (1, 256.0, 230.0)],
)
def test_streamline_wake_length_includes_oblique_endpoint(step, length, wd):
    target = length * wd2uv(np.array([wd]))[0]
    outside = target * 1.00001
    options = dict(
        frame=f"streamlines_{step}",
        partial_wakes="centre",
        max_wake_length_km=length / 1000.0,
    )
    algo = _farm_algo([(0.0, 0.0), target], JENSEN, [wd], **options)
    source = _farm_algo([(0.0, 0.0)], JENSEN, [wd], **options)
    with foxes.Engine.new("numpy", verbosity=0):
        farm = algo.calc_farm()
        points = source.calc_points(
            source.calc_farm(), np.array([[*target, 92.0], [*outside, 92.0]])
        )
    assert farm[FV.REWS].values[0, 1] < 7.0
    assert points[FV.WS].values[0, 1] == pytest.approx(8.0)
    np.testing.assert_allclose(farm[FV.REWS].values[:, 1], points[FV.WS].values[:, 0])


def test_streamline_excludes_geometry_beyond_wake_length():
    northwest, south = uv2wd(np.array([[-0.5, np.sqrt(3) / 2], [0.0, -1.0]]))

    class Bend(foxes.input.states.StatesTable):
        def calculate(self, algo, mdata, fdata, tdata):
            result = super().calculate(algo, mdata, fdata, tdata)
            x, y, _ = np.moveaxis(tdata[FC.TARGETS], -1, 0)
            result[FV.WD] = np.where(
                (abs(x - 100.0) < 1.0) & (abs(y) < 1.0),
                northwest,
                np.where((abs(x - 50.0) < 1.0) & (y > 20.0), south, result[FV.WD]),
            )
            return result

    options = dict(frame="streamlines_100", partial_wakes="centre", state_type=Bend)
    points = np.array([[80.0, 0.0, 85.0], [50.0, -1.0, 85.0]])
    with foxes.Engine.new("numpy", verbosity=0):
        results = []
        for length in (0.2, 0.25, 0.3):
            algo = _farm_algo(
                [(0.0, 0.0)], JENSEN, [270], max_wake_length_km=length, **options
            )
            farm = algo.calc_farm()
            if length == 0.3:
                with pytest.raises(RuntimeError, match="self-intersection"):
                    algo.calc_points(farm, points)
            else:
                results.append(algo.calc_points(farm, points)[FV.WS])
    assert np.all(results[1].values < 7.0)
    np.testing.assert_allclose(*results, atol=1e-12, rtol=0)


@pytest.mark.parametrize("frame", ["streamlines_100", "straight_mean_wd"])
def test_state_dependent_layout_keeps_original_rows_after_selection(frame):
    options = dict(frame=frame, partial_wakes="centre", max_wake_length_km=1.0)
    args = ([(0.0, 0.0), (500.0, 0.0)], JENSEN, [270, 270, 270])
    with foxes.Engine.new("numpy", chunk_size_states=1, verbosity=0):
        full = _farm_algo(*args, **options)
        subset = _farm_algo(*args, **options)
        for algo in (full, subset):
            algo.farm.turbines[0].xy = np.array([[0.0, 0.0], [0.0, 300.0], [0.0, 0.0]])
        expected = full.calc_farm()
        selected = subset.calc_farm(sel={FC.STATE: ["s2", "s1"]})
    assert selected[FV.REWS].sel({FC.STATE: "s1"}).values[1] == pytest.approx(8.0)
    for var in (FV.Y, FV.REWS):
        np.testing.assert_allclose(
            selected[var], expected[var].sel({FC.STATE: selected[FC.STATE]})
        )


@pytest.mark.parametrize("frame", ["streamlines_100", "streamlines_100_unclipped"])
@pytest.mark.parametrize(
    "algorithm",
    [
        foxes.algorithms.Downwind,
        foxes.algorithms.Iterative,
        foxes.algorithms.Sequential,
    ],
)
def test_streamline_ambient_farm_skips_wake_certification(frame, algorithm):
    options = dict(frame=frame, partial_wakes="grid9", max_wake_length_km=1.0)
    args = ([(0.0, 0.0), (500.0, 0.0)], GAUSSIAN, [270, 90])
    with foxes.Engine.new("numpy", verbosity=0):
        if algorithm is foxes.algorithms.Sequential:
            algo = _farm_algo(
                *args,
                algorithm=algorithm,
                ambient=True,
                **options,
                points=np.array([[200.0, 0.0, 90.0]]),
            )
            steps = list(algo)
            rews = np.concatenate([farm[FV.REWS].values for farm, _ in steps])
            np.testing.assert_allclose(
                np.concatenate([points[FV.WS].values for _, points in steps]), 8.0
            )
        else:
            algo = _farm_algo(*args, algorithm=algorithm, **options)
            rews = algo.calc_farm(ambient=True)[FV.REWS].values
    np.testing.assert_allclose(rews, np.full((2, 2), 8.0))


def test_streamline_rejects_nonfinite_direction_between_hubs():
    class MissingDirection(foxes.input.states.StatesTable):
        def calculate(self, algo, mdata, fdata, tdata):
            result = super().calculate(algo, mdata, fdata, tdata)
            x = tdata[FC.TARGETS][..., 0]
            result[FV.WD] = np.where((x > 70.0) & (x < 130.0), np.nan, result[FV.WD])
            return result

    algo = _farm_algo(
        [(0.0, 0.0), (500.0, 0.0)],
        JENSEN,
        [270],
        state_type=MissingDirection,
        frame="streamlines_100",
        partial_wakes="centre",
        max_wake_length_km=1.0,
    )
    with (
        foxes.Engine.new("numpy", verbosity=0),
        pytest.raises(
            ValueError, match=r"Nonfinite wind direction.*s0.*column 0, step 1"
        ),
    ):
        algo.calc_farm()


def test_straight_mean_wd_is_default_and_keeps_model_book_alias():
    args = ([(0, 0), (600, 0)], JENSEN, [270, 90])
    with foxes.Engine.new("numpy", verbosity=0):
        default = _farm_algo(*args, frame="straight_mean_wd")
        # Use the same farm and states to compare the implicit default and explicit alias.
        implicit = foxes.algorithms.Downwind(
            default.farm, default.states, [JENSEN], verbosity=0
        )
        alias = _farm_algo(*args, frame="rotor_wd")
        assert implicit.wake_frame.name == "straight_mean_wd"
        expected = default.calc_farm()
        for algo in (implicit, alias):
            np.testing.assert_array_equal(algo.calc_farm()[FV.REWS], expected[FV.REWS])


def test_downwind_consumes_slice_bounds_and_hub_outputs_from_custom_frame():
    visited = []

    class SelectiveFrame(WakeFrame):
        def output_farm_vars(self, algo):
            return [FV.AMB_HUB_WD]

        def ordered_model_data_vars(self, algo):
            return ("custom_hits",)

        def calc_order(self, algo, mdata, fdata):
            x = fdata[FV.TXYH][..., 0]
            order = x.argsort(axis=1)
            hits = np.zeros((len(order), algo.n_turbines, algo.n_turbines), dtype=bool)
            hits[:, 0, 2] = True
            mdata.add("custom_hits", hits, (FC.STATE, FC.TURBINE, FC.TARGET_TURBINE))
            mdata.add("source_x", x.copy(), (FC.STATE, FC.TURBINE))
            return order

        def get_farm_wake_targets(self, algo, mdata, fdata):
            return {JENSEN: (np.array([[2, 3], [0, 0], [0, 0]]), mdata["custom_hits"])}

        def get_wake_coos(self, algo, mdata, fdata, tdata, downwind_index):
            np.testing.assert_array_equal(mdata["source_x"], fdata[FV.TXYH][..., 0])
            points = tdata[FC.TARGETS]
            visited.append((downwind_index, points[0, :, 0, 0].tolist()))
            return points - fdata[FV.TXYH][:, downwind_index, None, None, :]

    book = foxes.ModelBook()
    book.wake_frames["selective"] = SelectiveFrame()
    with foxes.Engine.new("numpy", verbosity=0):
        result = _farm_run(
            [(600, 0), (1200, 0), (0, 0)],
            JENSEN,
            [270],
            frame="selective",
            mbook=book,
        )

    np.testing.assert_array_equal(result[FV.AMB_HUB_WD], [[270, 270, 270]])
    assert visited == [(0, [1200])]
    assert result[FV.REWS].values[0, 0] == pytest.approx(8.0)
    assert result[FV.REWS].values[0, 1] < 7.9


@pytest.mark.parametrize("wake", [JENSEN, GAUSSIAN])
def test_straight_slices_keep_all_hits_with_opposing_rows(wake, monkeypatch):
    contribution = NoGround.contribute_to_farm_wakes
    recorded = []

    def capture(self, algo, mdata, fdata, tdata, source, deltas, model, partial):
        if FC.FARM_WAKE_HITS in tdata:
            hubs = fdata[FV.TXYH]
            targets = tdata[FC.TARGETS][:, :, 0]
            hits = tdata[FC.FARM_WAKE_HITS][:, :, 0]
            target_index = np.argmax(
                np.all(hubs[:, None] == targets[:, :, None], axis=-1), axis=-1
            )
            np.testing.assert_array_equal(np.diff(target_index, axis=1), 1)
            assert hits[:, 0].any() and hits[:, -1].any()
            order = fdata[FV.ORDER]
            recorded.append(
                (
                    order[:, source].copy(),
                    np.take_along_axis(order, target_index, 1),
                    hits.copy(),
                )
            )
        return contribution(
            self, algo, mdata, fdata, tdata, source, deltas, model, partial
        )

    monkeypatch.setattr(NoGround, "contribute_to_farm_wakes", capture)
    directions = [270, 90, 267, 93]
    with foxes.Engine.new("numpy", chunk_size_states=4, verbosity=0):
        result = _farm_run(
            STAGGERED,
            wake,
            directions,
            state_type=_OpposingRows,
        )
        reference = _farm_run(
            STAGGERED, wake, directions, state_type=_OpposingRows, frame="row_reference"
        )

    x, y = np.asarray(STAGGERED).T
    row = np.digitize(y, ROWS)
    dx = x[None, None, :] - x[None, :, None]
    east = result[FV.AMB_HUB_WD].values > 180
    expected = (row[None, :, None] == row[None, None, :]) & (
        np.where(east[..., None], dx, -dx) > 0
    )
    actual = np.zeros_like(expected)
    for sources, targets, hits in recorded:
        actual[np.arange(len(sources))[:, None], sources[:, None], targets] = hits
    np.testing.assert_array_equal(actual, expected)
    n = len(STAGGERED)
    assert sum(hits.shape[1] for _, _, hits in recorded) < n * (n - 1) // 4
    assert np.count_nonzero(result[FV.REWS].values < 7.9) == 32

    with foxes.Engine.new("threads", n_procs=2, chunk_size_states=1, verbosity=0):
        split = _farm_run(STAGGERED, wake, directions, state_type=_OpposingRows)
    for variable in (FV.REWS, FV.CT, FV.P):
        np.testing.assert_allclose(result[variable], reference[variable], atol=1e-10)
        np.testing.assert_allclose(result[variable], split[variable], atol=1e-10)


@pytest.mark.parametrize("frame", ["straight_mean_wd", "straight"])
def test_finite_wake_length_keeps_contiguous_slices(frame, monkeypatch):
    contribution = NoGround.contribute_to_farm_wakes
    source_targets = []

    def capture(self, algo, mdata, fdata, tdata, source, deltas, model, partial):
        if source == 0:
            source_targets.extend(tdata[FC.TARGETS][0, :, 0, 0].tolist())
            assert all(np.shares_memory(delta, delta.base) for delta in deltas.values())
        return contribution(
            self, algo, mdata, fdata, tdata, source, deltas, model, partial
        )

    monkeypatch.setattr(NoGround, "contribute_to_farm_wakes", capture)
    positions = [(0, 0), (100, 900), (400, 0), (500, 70), (502, 0), (1300, 0)]
    with foxes.Engine.new("numpy", verbosity=0):
        result = _farm_run(
            positions, JENSEN, [270], frame=frame, max_wake_length_km=0.503
        )

    expected = [400, 500, 502] if frame == "straight" else [100, 400, 500, 502]
    assert source_targets == expected
    assert result[FV.REWS].values[0, 5] == pytest.approx(8.0)


@pytest.mark.parametrize("frame", ["straight_mean_wd", "straight"])
@pytest.mark.parametrize(
    "algorithm", [foxes.algorithms.Downwind, foxes.algorithms.Iterative]
)
def test_off_axis_farm_cutoff_is_independent_of_state_chunks(frame, algorithm):
    positions = [(0.0, 0.0), np.array([[499.0, 50.0], [490.0, 50.0]])]
    results = []
    for chunk_size in (1, 2):
        algo = _farm_algo(
            positions,
            JENSEN,
            [270, 270],
            frame=frame,
            algorithm=algorithm,
            partial_wakes="top_hat",
            max_wake_length_km=0.5,
        )
        for turbine in algo.farm.turbines:
            turbine.H = 90.0
        with foxes.Engine.new("numpy", chunk_size_states=chunk_size, verbosity=0):
            results.append(algo.calc_farm()[FV.REWS].values[:, 1])
    assert np.all(results[0] < 7.9)
    np.testing.assert_array_equal(*results)


@pytest.mark.parametrize(
    "frame", ["straight_mean_wd", "straight", "straight_mean_wd_farmo"]
)
def test_off_axis_point_cutoff_is_independent_of_other_targets(frame):
    algo = _farm_algo([(0.0, 0.0)], JENSEN, [270], frame=frame, max_wake_length_km=0.5)
    algo.farm.turbines[0].H = 90.0
    points = np.array([[490.0, 50.0, 90.0], [499.0, 50.0, 90.0], [495.0, 30.0, 90.0]])
    with foxes.Engine.new("numpy", verbosity=0):
        farm = algo.calc_farm()
        alone = algo.calc_points(farm, points[1:2])
        batched = algo.calc_points(farm, points)
    assert alone[FV.WS].values[0, 0] < 7.9
    np.testing.assert_array_equal(
        alone[FV.WS].values[:, 0], batched[FV.WS].values[:, 1]
    )


@pytest.mark.parametrize(
    "distance, length, active",
    [(500.0, 0.5, True), (500.01, 0.5, False), (500.01, np.inf, True)],
)
def test_straight_keeps_exact_axial_limit(distance, length, active):
    algo = _farm_algo(
        [(0, 0), (distance, 0)],
        JENSEN,
        [270],
        max_wake_length_km=length,
    )
    for turbine in algo.farm.turbines:
        turbine.H = 90.0
    with foxes.Engine.new("numpy", verbosity=0):
        result = algo.calc_farm()
    rews = result[FV.REWS].values[0, 1]
    if active:
        assert rews < 7.9
    else:
        assert rews == pytest.approx(8.0, abs=1e-12)


def test_straight_keeps_rotor_samples_straddling_axial_limit():
    class TurnedRotor(foxes.input.states.StatesTable):
        def calculate(self, algo, mdata, fdata, tdata):
            result = super().calculate(algo, mdata, fdata, tdata)
            result[FV.WD] = np.where(tdata[FC.TARGETS][..., 0] > 250, 330, 270)
            return result

    positions = [(0, 0), (520, 0)]
    options = dict(
        state_type=TurnedRotor,
        rotor_model="grid9",
        partial_wakes="rotor_points",
        max_wake_length_km=0.5,
    )
    with foxes.Engine.new("numpy", verbosity=0):
        result = _farm_run(positions, JENSEN, [270], **options)
        reference = _farm_run(
            positions, JENSEN, [270], frame="straight_mean_wd", **options
        )
    assert reference[FV.REWS].values[0, 1] < 7.9
    np.testing.assert_allclose(result[FV.REWS], reference[FV.REWS], atol=1e-12)


def test_straight_spatial_screening_matches_blocked_gaussian_lookup(monkeypatch):
    spatial_targets = straight_module._spatial_targets
    screened = []

    def capture(*args):
        candidates = spatial_targets(*args)
        assert candidates is not None
        screened.append(np.diff(candidates[0]).max())
        return candidates

    options = dict(
        state_type=_OpposingRows,
        partial_wakes="gaussian_lookup",
        max_wake_length_km=1.6,
    )
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        monkeypatch.setattr(straight_module, "_spatial_targets", capture)
        result = _farm_run(STAGGERED, GAUSSIAN, [270, 90], **options)
        monkeypatch.setattr(straight_module, "_spatial_targets", lambda *args: None)
        blocked = _farm_run(STAGGERED, GAUSSIAN, [270, 90], **options)
    assert screened and max(screened) < len(STAGGERED)
    assert np.count_nonzero(result[FV.REWS].values < 7.9) > 0
    np.testing.assert_array_equal(result[FV.ORDER], blocked[FV.ORDER])
    np.testing.assert_allclose(result[FV.REWS], blocked[FV.REWS], atol=1e-12)


def test_straight_spatial_budget_is_per_state_not_per_source(monkeypatch):
    algo = _farm_algo(
        [(0, 0)], JENSEN, [270, 270], max_wake_length_km=8, partial_wakes="top_hat"
    )
    algo.initialize()
    xy = np.indices((24, 24)).reshape(2, -1).T * 600.0
    hubs = np.zeros((2, len(xy), 3))
    hubs[0, :, :2] = xy
    hubs[1, :, :2] = 2 * xy
    st = (FC.STATE, FC.TURBINE)
    mdata = MData({FC.STATE: np.arange(2)}, {FC.STATE: (FC.STATE,)})
    fdata = FData(
        {
            FV.TXYH: hubs,
            FV.D: np.broadcast_to([[126.0], [100.0]], hubs.shape[:2]),
            FV.AMB_HUB_WD: np.full(hubs.shape[:2], 270.0),
        },
        {FV.TXYH: (*st, FC.XYH), FV.D: st, FV.AMB_HUB_WD: st},
    )
    spatial_targets = straight_module._spatial_targets
    counts = []

    def capture(*args):
        candidates = spatial_targets(*args)
        counts.append(None if candidates is None else np.diff(candidates[0]))
        return candidates

    monkeypatch.setattr(straight_module, "_spatial_targets", capture)
    screened = algo.wake_frame._hits(algo, mdata, fdata)[JENSEN]
    wide, narrow = counts
    assert wide is not None and wide.max() > 128
    assert narrow is not None and narrow.sum() < wide.sum()

    counts.clear()
    monkeypatch.setattr(straight_module, "_MAX_SPATIAL_CANDIDATES", narrow.sum())
    mixed = algo.wake_frame._hits(algo, mdata, fdata)[JENSEN]
    assert counts[0] is None
    np.testing.assert_array_equal(counts[1], narrow)

    monkeypatch.setattr(straight_module, "_MAX_SPATIAL_CANDIDATES", 0)
    blocked = algo.wake_frame._hits(algo, mdata, fdata)[JENSEN]
    assert blocked.nnz > 0
    assert (screened != blocked).nnz == (mixed != blocked).nnz == 0


def test_straight_agrees_across_farm_solvers_and_default_point_outputs():
    def make(algorithm):
        return _farm_algo(
            STAGGERED,
            JENSEN,
            [270, 90],
            algorithm=algorithm,
            state_type=_OpposingRows,
        )

    points = np.array([[1000, 0, 90], [150, 1800, 90]])
    with foxes.Engine.new("numpy", chunk_size_states=1, verbosity=0):
        downwind = make(foxes.algorithms.Downwind)
        expected = downwind.calc_farm()
        np.testing.assert_array_equal(
            expected[FV.AMB_HUB_WD],
            downwind.calc_farm(outputs="farm_results_default")[FV.AMB_HUB_WD],
        )
        point_results = downwind.calc_points(expected, points)
        generated = downwind.calc_outputs(
            farm_results=expected, outputs=foxes.models.outputs.PointCalculator(points)
        )
        np.testing.assert_allclose(generated[FV.WS], point_results[FV.WS])
        embedded = downwind.calc_farm(
            outputs=foxes.models.outputs.PointCalculator(points)
        )
        np.testing.assert_allclose(embedded[FV.WS], point_results[FV.WS])

        iterative = make(foxes.algorithms.Iterative).calc_farm()
        sequential = make(foxes.algorithms.Sequential)
        for _ in sequential:
            pass

    for result in (iterative, sequential.farm_results):
        np.testing.assert_allclose(result[FV.REWS], expected[FV.REWS], atol=1e-10)
        np.testing.assert_array_equal(result[FV.AMB_HUB_WD], expected[FV.AMB_HUB_WD])


def test_straight_gaussian_omits_a_miss_inside_the_chunk_slice():
    positions = [(0, 0), (850, 0), (1700, 570)]
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        joined = _farm_run(positions, GAUSSIAN, [252, 270])
    with foxes.Engine.new("numpy", chunk_size_states=1, verbosity=0):
        split = _farm_run(positions, GAUSSIAN, [252, 270])
    np.testing.assert_allclose(joined[FV.REWS], split[FV.REWS], rtol=0, atol=1e-12)
    rews = joined[FV.REWS].values
    assert rews[0, 2] < 7.9
    assert rews[1, 1] < 7.9
    assert rews[1, 2] == pytest.approx(8.0, abs=1e-12)


def test_straight_repairs_only_states_with_backward_hits():
    class MixedFlow(foxes.input.states.StatesTable):
        def calculate(self, algo, mdata, fdata, tdata):
            result = super().calculate(algo, mdata, fdata, tdata)
            y = tdata[FC.TARGETS][..., 1]
            result[FV.WD] = np.where(y < ROWS[0], 270.0, result[FV.WD])
            return result

    positions = [(0, 0), (100, 1800), (900, 0), (1000, 1800), (1800, 0), (1900, 1800)]
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        result = _farm_run(positions, JENSEN, [270, 90], state_type=MixedFlow)
        reference = _farm_run(
            positions, JENSEN, [270, 90], state_type=MixedFlow, frame="row_reference"
        )

    np.testing.assert_array_equal(result[FV.ORDER][0], np.arange(len(positions)))
    rank = np.argsort(result[FV.ORDER][1].values)
    assert np.all(np.diff(rank[[0, 2, 4]]) > 0)
    assert np.all(np.diff(rank[[5, 3, 1]]) > 0)
    np.testing.assert_allclose(result[FV.REWS], reference[FV.REWS], atol=1e-12)


def test_straight_jensen_retains_partial_rotor_overlap():
    positions = [(900, 128), (0, 0)]
    with foxes.Engine.new("numpy", verbosity=0):
        result = _farm_run(positions, JENSEN, [270])
        reference = _farm_run(positions, JENSEN, [270], frame="row_reference")
    assert 7.6 < result[FV.REWS].values[0, 0] < 7.99
    np.testing.assert_allclose(result[FV.REWS], reference[FV.REWS], atol=1e-12)


@pytest.mark.parametrize("frame", ["straight_mean_wd", "straight"])
@pytest.mark.parametrize(
    "wake, partial_wakes, offset",
    [
        (JENSEN, "top_hat", 105.0),
        (JENSEN, "axiwake4", 105.0),
        (GAUSSIAN, "gaussian_lookup", 20.0),
    ],
)
def test_partial_wakes_use_the_receiving_rotor_diameter(
    frame, wake, partial_wakes, offset
):
    algo = _farm_algo(
        [(0.0, 0.0), (500.0, offset), (500.0, -offset)],
        wake,
        [270],
        frame=frame,
        partial_wakes=partial_wakes,
    )
    for turbine, diameter in zip(algo.farm.turbines, (60.0, 45.0, 180.0)):
        turbine.H = 90.0
        turbine.D = diameter
    with foxes.Engine.new("numpy", verbosity=0):
        small, large = algo.calc_farm()[FV.REWS].values[0, 1:]
    if wake == JENSEN:
        # A 50 m wake radius reaches only the 90 m receiver radius.
        assert small == pytest.approx(8.0)
        assert large < 7.9
    else:
        # The smaller near-centre disk samples more of the strong Gaussian core.
        assert small < large < 7.9


@pytest.mark.parametrize("partial_wakes", ["centre", "rotor_points", "grid1"])
def test_straight_centre_only_does_not_create_overlap_cycles(partial_wakes):
    class OpposingHubs(foxes.input.states.StatesTable):
        def calculate(self, algo, mdata, fdata, tdata):
            result = super().calculate(algo, mdata, fdata, tdata)
            result[FV.WD] = np.where(tdata[FC.TARGETS][..., 0] < 250, 270.0, 90.0)
            return result

    algo = _farm_algo(
        [(0.0, 0.0), (500.0, 100.0)],
        JENSEN,
        [270],
        state_type=OpposingHubs,
        rotor_model="centre",
        partial_wakes=partial_wakes,
    )
    for turbine in algo.farm.turbines:
        turbine.H = 90.0
    with foxes.Engine.new("numpy", verbosity=0):
        result = algo.calc_farm()
    np.testing.assert_allclose(result[FV.REWS], 8.0, atol=1e-12)


def test_straight_uses_state_dependent_hub_offsets():
    positions = [np.array([[0, 0], [0, 0]]), np.array([[800, 0], [800, 1800]])]
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        result = _farm_run(positions, JENSEN, [270, 270])

    assert result[FV.REWS].values[0, 1] < 7.9
    assert result[FV.REWS].values[1, 1] == pytest.approx(8.0, abs=1e-12)


def test_straight_planar_sampling_does_not_create_hits_at_equal_axial_positions():
    positions = [(900, 80), (0, 0), (0, 160)]
    with foxes.Engine.new("numpy", verbosity=0):
        result = _farm_run(
            positions,
            GAUSSIAN,
            [270],
            rotor_model="grid9",
            partial_wakes="rotor_points",
        )
    np.testing.assert_allclose(result[FV.REWS].values[0, 1:], 8.0, atol=1e-12)
    assert result[FV.REWS].values[0, 0] < 7.9


def test_straight_rejects_a_three_turbine_cycle():
    class TriangleFlow(foxes.input.states.StatesTable):
        def calculate(self, algo, mdata, fdata, tdata):
            result = super().calculate(algo, mdata, fdata, tdata)
            x, y, _ = np.moveaxis(tdata[FC.TARGETS], -1, 0)
            result[FV.WD] = np.where(
                result[FV.WD] == 270,
                270,
                np.where(y > 300, 30, np.where(x > 350, 150, 270)),
            )
            return result

    positions = [(0, 0), (700, 0), (350, 606)]
    with foxes.Engine.new("numpy", chunk_size_states=2, verbosity=0):
        with pytest.raises(ValueError, match=r"Cyclic.*state 's1'.*\[0, 1, 2\]"):
            _farm_run(positions, JENSEN, [270, 90], state_type=TriangleFlow)
        limited = _farm_run(
            positions,
            JENSEN,
            [270, 90],
            state_type=TriangleFlow,
            max_wake_length_km=0.6,
        )
    np.testing.assert_allclose(limited[FV.REWS], 8.0, atol=1e-12)
