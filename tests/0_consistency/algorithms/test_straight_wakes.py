import numpy as np
import pandas as pd
import pytest

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.core import WakeFrame
from foxes.models.ground_models.no_ground import NoGround
from foxes.models.wake_frames import StraightMeanWD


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
def test_finite_wake_length_trims_both_ends_but_keeps_gaps(frame, monkeypatch):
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

    assert source_targets == [400, 500, 502]
    assert result[FV.REWS].values[0, 5] == pytest.approx(8.0)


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
