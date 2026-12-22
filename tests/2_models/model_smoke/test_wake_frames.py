from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.distance import cdist

import foxes.constants as FC
import foxes.variables as FV
from foxes.config import config
from foxes.core import FData, MData, TData
from foxes.models.wake_deflections.jimenez import JimenezDeflection
from foxes.models.wake_deflections.no_deflection import NoDeflection
from foxes.models.wake_frames import Streamlines2D
from foxes.models.wake_frames import seq_dynamic_wakes
from foxes.models.wake_frames.dynamic_wakes import DynamicWakes
from foxes.models.wake_frames.straight_mean_wd import StraightMeanWD
from foxes.models.wake_frames.seq_dynamic_wakes import SeqDynamicWakes
from foxes.utils import uv2wd, wd2uv

from _model_smoke_helpers import run_model_smoke


MODEL_PATHS = [
    "foxes.models.wake_frames.dynamic_wakes:DynamicWakes",
    "foxes.models.wake_frames.farm_order:FarmOrder",
    "foxes.models.wake_frames.straight_mean_wd:StraightMeanWD",
    "foxes.models.wake_frames.seq_dynamic_wakes:SeqDynamicWakes",
    "foxes.models.wake_frames.straight:Straight",
    "foxes.models.wake_frames.streamlines:Streamlines2D",
    "foxes.models.wake_frames.timelines:Timelines",
]


@pytest.mark.parametrize(
    "model_path",
    MODEL_PATHS,
    ids=lambda model_path: model_path.split(":")[1],
)
def test_wake_frames_smoke(model_path, tmp_path):
    run_model_smoke(model_path, tmp_path)


def _matrix_projection(points, source, wd):
    axes = np.zeros((len(wd), 3, 3), dtype=config.dtype_double)
    axes[:, 0, :2] = wd2uv(wd)
    axes[:, 1, 0] = -axes[:, 0, 1]
    axes[:, 1, 1] = axes[:, 0, 0]
    axes[:, 2, 2] = 1
    return np.einsum("stpd,sad->stpa", points - source[:, None, None], axes)


def _farm_data(hubs, fields):
    dims = (FC.STATE, FC.TURBINE)
    return FData(
        data={FV.TXYH: hubs, **fields},
        dims={FV.TXYH: (*dims, FC.XYH), **dict.fromkeys(fields, dims)},
    )


@pytest.mark.parametrize("block_size", [1, 2, 4])
def test_streamlines_projects_onto_closest_segment_across_blocks(
    block_size, monkeypatch
):
    frame = Streamlines2D(100.0, chunksize_steps=block_size)
    path = np.array(
        [[[[1000.0, 0.0], [1100.0, 0.0], [1100.0, 100.0], [1200.0, 100.0]]]]
    )
    monkeypatch.setattr(frame, "_get_streamlines", lambda *args: path)
    algo = SimpleNamespace(
        n_turbines=1,
        max_wake_length_km=0.3,
        states=SimpleNamespace(output_point_vars=lambda algo: [FV.WD, FV.WS]),
        wake_deflection=NoDeflection(),
    )
    fdata = _farm_data(np.array([[[1000.0, 0.0, 90.0]]]), {})
    mdata = MData()
    targets = TData.from_points(
        np.array(
            [
                [
                    [1105.0, 20.0, 95.0],
                    [1110.0, -10.0, 90.0],
                    [1050.0, 50.0, 90.0],
                    [1200.0, 100.0, 90.0],
                    [1230.0, 100.0, 90.0],
                    [700.0, 7.0, 90.0],
                ]
            ]
        )
    )

    projected = frame.get_wake_coos(algo, mdata, fdata, targets, 0)
    np.testing.assert_allclose(
        projected[0, :, 0],
        [
            [120.0, -5.0, 5.0],
            [100.0, -np.sqrt(200.0), 0.0],
            [50.0, 50.0, 0.0],
            [300.0, 0.0, 0.0],
            [np.nan, np.nan, 0.0],
            [-300.0, 7.0, 0.0],
        ],
    )
    ordering = frame.get_wake_coos(algo, mdata, fdata, targets, None)
    np.testing.assert_array_equal(ordering[0, 4, 0], [330.0, 0.0, 0.0])

    centreline = frame.get_centreline_points(
        algo, mdata, fdata, 0, np.array([[-300.0, 120.0, 330.0]])
    )
    np.testing.assert_allclose(
        centreline[0], [[700.0, 0.0, 90.0], [1100.0, 20.0, 90.0], [1200.0, 100.0, 90.0]]
    )


@pytest.mark.parametrize(
    "step, block_size, parameter", [(0.0, 2, "step"), (100.0, 0, "chunksize_steps")]
)
def test_streamlines_rejects_nonpositive_projection_steps(step, block_size, parameter):
    with pytest.raises(ValueError, match=parameter):
        Streamlines2D(step, chunksize_steps=block_size)


@pytest.mark.parametrize(
    "last_step, check, crosses",
    [
        ([0.0, -1.0], True, True),
        ([0.0, -1.0], False, True),
        ([-0.6, -0.8], True, False),
    ],
)
def test_streamlines_detects_crossing_between_knots(last_step, check, crosses):
    wd = iter(uv2wd(np.array([[1.0, 0.0], [-0.5, np.sqrt(3) / 2], last_step])))
    frame = Streamlines2D(1.0, intersection_error=check)
    algo = SimpleNamespace(
        max_wake_length_km=0.003,
        states=SimpleNamespace(
            calculate=lambda *args: {FV.WD: np.array([[[next(wd)]]])}
        ),
    )
    fdata = _farm_data(np.array([[[0.0, 0.0, 90.0]]]), {})
    mdata = MData()
    if check and crosses:
        with pytest.raises(RuntimeError, match="self-intersection.*segments 0 and 2"):
            frame._get_streamlines(algo, mdata, fdata)
    else:
        path = frame._get_streamlines(algo, mdata, fdata)[0, 0]
        assert path[2, 1] > 0.0
        assert (path[3, 1] < 0.0) == crosses


@pytest.mark.parametrize("dtype,n_points", [(np.float32, 1), (np.float64, 9)])
def test_straight_mean_wd_projection_matches_matrix(dtype, n_points):
    rng = np.random.default_rng(328)
    hubs = rng.uniform(0, 1500, (4, 2, 3)).astype(dtype)
    wd = np.array([[180, 70], [270, 110], [0, 280], [360, 330]], dtype=dtype)
    points = rng.uniform(0, 1500, (4, 5, 2 * n_points, 3)).astype(dtype)[:, :, ::2]
    points[0, 0, 0] = hubs[0, 1]
    points.flags.writeable = False
    fdata = _farm_data(hubs, {FV.WD: wd})
    tdata = TData.from_tpoints(points, np.full(n_points, 1 / n_points))
    algo = SimpleNamespace(wake_deflection=NoDeflection())

    result = StraightMeanWD().get_wake_coos(algo, MData(), fdata, tdata, 1)

    expected = _matrix_projection(points, hubs[:, 1], wd[:, 1])
    assert result.dtype == expected.dtype
    np.testing.assert_allclose(result, expected, rtol=1e-14, atol=1e-12)
    np.testing.assert_array_equal(result[0, 0, 0], np.zeros(3))


def test_straight_mean_wd_preserves_nonfinite_coordinate_propagation():
    hubs = np.zeros((1, 1, 3))
    wd = np.array([[0.0]])
    points = np.array([[[[np.inf, 2, 3]], [[1, np.nan, 4]], [[1, 2, np.inf]]]])
    fdata = _farm_data(hubs, {FV.WD: wd})
    algo = SimpleNamespace(wake_deflection=NoDeflection())
    tdata = TData.from_tpoints(points, np.ones(1))

    with np.errstate(invalid="raise"):
        result = StraightMeanWD().get_wake_coos(algo, MData(), fdata, tdata, 0)

    np.testing.assert_array_equal(
        result, _matrix_projection(points, hubs[:, 0], wd[:, 0])
    )


def test_straight_mean_wd_preserves_deflection_near_downwind_threshold():
    frame = StraightMeanWD()
    deflection = JimenezDeflection(rotate=True)
    algo = SimpleNamespace(wake_frame=frame, wake_deflection=deflection, n_turbines=1)
    hubs = np.array([[[0.0, 0.0, 90.0]]])
    x = np.array([-1.0, 1e-8 - 1e-12, 1e-8 + 1e-12, 500.0])
    points = np.broadcast_to(
        np.stack((x, np.full(4, 5.0), np.full(4, 95.0)), axis=-1)[None, :, None],
        (1, 4, 2, 3),
    )
    weights = np.array([0.25, 0.75])
    fields = {FV.WD: [[270.0]], FV.CT: [[0.8]], FV.YAWM: [[20.0]], FV.D: [[100.0]]}
    fdata = _farm_data(
        hubs, {name: np.array(values) for name, values in fields.items()}
    )
    mdata = MData()
    tdata = TData.from_tpoints(points, weights)
    ref_tdata = TData.from_tpoints(points, weights)
    raw = _matrix_projection(points, hubs[:, 0], fdata[FV.WD][:, 0])
    expected = deflection.calc_deflection(algo, mdata, fdata, ref_tdata, 0, raw.copy())

    result = frame.get_wake_coos(algo, mdata, fdata, tdata, 0)

    np.testing.assert_allclose(result, expected, rtol=1e-14, atol=1e-12)
    np.testing.assert_allclose(tdata[FC.WDEFL_ROT_ANGLE], ref_tdata[FC.WDEFL_ROT_ANGLE])
    np.testing.assert_array_equal(
        tdata[FC.WDEFL_ROT_ANGLE][0, :, 0] != 0, [False, False, True, True]
    )


def test_dynamic_wakes_projects_mixed_precision_target_offsets(monkeypatch):
    frame = DynamicWakes(max_age=1)
    wake = np.array([[[0, 0, 100, 20]]], dtype=np.float32)
    monkeypatch.setattr(frame, "_calc_wakes", lambda *args: (wake, 0))
    algo = SimpleNamespace(wake_deflection=NoDeflection())
    mdata = MData(states_i0=0)
    fdata = _farm_data(wake[..., :3], {FV.WD: np.array([[225.0]])})
    points = np.array([[[[3, 4, 103], [4, 3, 95], [40, 40, 100]]]], dtype=np.float32)
    tdata = TData.from_tpoints(points, np.full(3, 1 / 3))

    result = frame.get_wake_coos(algo, mdata, fdata, tdata, 0)

    inv_sqrt2 = 1 / np.sqrt(2)
    np.testing.assert_allclose(
        result[0, 0],
        [
            [20 + 7 * inv_sqrt2, inv_sqrt2, 3],
            [20 + 7 * inv_sqrt2, -inv_sqrt2, -5],
            [1e20, 1e20, 0],
        ],
        rtol=1e-14,
    )
    np.testing.assert_array_equal(tdata[FC.STATES_SEL], np.zeros((1, 1, 3)))


def test_seq_dynamic_wakes_bounds_distance_blocks_and_preserves_nearest_ties(
    monkeypatch,
):
    frame = SeqDynamicWakes()
    traces = np.array([[-2, 0, 100], [2, 0, 100], [5, 0, 100], [9, 0, 100.0]])
    frame._traces_p = traces[:, None]
    frame._traces_v = np.tile([1.0, 0.0, 0.0], (len(traces), 1, 1))
    frame._traces_l = np.array([[11.0], [22.0], [33.0], [44.0]])
    frame._dt = np.full(len(traces) - 1, 4.0)
    algo = SimpleNamespace(states=SimpleNamespace(counter=len(traces) - 1))
    points = np.repeat([[0.0, 0.0, 100.0]], 8, axis=0)
    points[:, 0] = [0, 2, 3, 5, 8, 9, 10, 15]
    fdata = _farm_data(traces[None, -1:], {})
    tdata = TData.from_tpoints(points.reshape(1, 4, 2, 3), np.full(2, 0.5))
    sizes = []

    def checked_cdist(block, candidates):
        sizes.append(len(block) * len(candidates))
        return cdist(block, candidates)

    monkeypatch.setattr(seq_dynamic_wakes, "_TRACE_DISTANCE_BLOCK_SIZE", 12)
    monkeypatch.setattr(seq_dynamic_wakes, "cdist", checked_cdist)

    result = frame.get_wake_coos(algo, MData(), fdata, tdata, 0)

    expected = cdist(points, traces).argmin(axis=1)
    assert len(sizes) > 1 and max(sizes) <= 12 and sum(sizes) == 32
    np.testing.assert_array_equal(tdata[FC.STATES_SEL].ravel(), expected)
    np.testing.assert_array_equal(
        result[..., 0].ravel(), [13, 22, 23, 33, 43, 44, 45, 1e20]
    )
