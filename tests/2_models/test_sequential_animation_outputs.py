"""Model-book animation adapters for state-by-state execution."""

from shutil import which

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pytest

import foxes
import foxes.constants as FC
import foxes.variables as FV
from foxes.algorithms.iterative.models.convergence import ConvVarDelta
from foxes.models.outputs import FlowAnimation


def test_animation_namespace_ownership():
    # Animation composition and Sequential plugins have separate owning packages.
    assert foxes.models.outputs.Animator.__module__ == "foxes.models.outputs.animator"
    assert not hasattr(foxes, "output")
    assert not hasattr(foxes, "output")
    for name in (
        "SeqFlowAnimationPlugin",
        "SeqWakeDebugPlugin",
        "SeqAnimationOutputPlugin",
    ):
        cls = getattr(foxes.models.seq_plugins, name)
        assert cls.__module__.startswith("foxes.models.seq_plugins.")
        assert not hasattr(foxes, "output")
        assert not hasattr(foxes.models.outputs, name)


def _algorithm(plugin):
    states = foxes.input.states.StatesTable(
        pd.DataFrame(
            {FV.WS: [7.0, 8.0, 9.0], FV.WD: [270.0, 275.0, 280.0]},
            index=pd.date_range("2020-01-01", periods=3, freq="min"),
        ),
        output_vars=[FV.WS, FV.WD, FV.TI, FV.RHO],
        fixed_vars={FV.TI: 0.07, FV.RHO: 1.225},
    )
    farm = foxes.WindFarm()
    for x in (0.0, 600.0):
        farm.add_turbine(
            foxes.Turbine(xy=[x, 0.0], turbine_models=["NREL5MW"]), verbosity=0
        )
    return foxes.algorithms.Sequential(
        farm,
        states,
        plugins=[plugin],
        wake_models=["Jensen_linear_k007"],
        wake_frame="seq_dyn_wakes_1min",
        conv_crit=ConvVarDelta({FV.REWS: 1e-6}),
        verbosity=0,
    )


@pytest.fixture(autouse=True)
def _headless():
    backend = plt.get_backend()
    plt.switch_backend("Agg")
    try:
        yield
    finally:
        plt.close("all")
        plt.switch_backend(backend)


@pytest.mark.parametrize("suffix", ["gif", "mp4"])
@pytest.mark.parametrize("debug", [False, True])
def test_real_sequential_animation(tmp_path, suffix, debug):
    if suffix == "mp4" and which("ffmpeg") is None:
        pytest.skip("MP4 encoding requires ffmpeg")
    plugin = foxes.models.seq_plugins.SeqAnimationOutputPlugin(
        [f"create_{suffix}"], debug=debug
    )
    algo = _algorithm(plugin)
    output = algo.mbook.outputs[f"create_{suffix}"]
    output.out_dir = tmp_path
    output.grid_pars = {"n_img_points": (3, 3)}
    output.figsize = (3, 3)
    with foxes.Engine.new("single", chunk_size_points=4, verbosity=0):
        for _ in algo:
            assert not list(tmp_path.iterdir())
    path = tmp_path / f"ani_WS.{suffix}"
    if suffix == "gif":
        with Image.open(path) as gif:
            assert gif.n_frames == 3
            assert gif.size == (300, 300)
    else:
        assert path.read_bytes()[4:8] == b"ftyp"
    assert not plt.get_fignums()
    assert all(not chunks for _, _, _, chunks in plugin._runs)


@pytest.mark.parametrize("selection", [None, [1], []])
def test_sequential_selection_and_numerical_values(tmp_path, monkeypatch, selection):
    output = FlowAnimation(
        out_dir=tmp_path,
        states_isel=selection,
        grid_pars={"n_img_points": (2, 2)},
    )
    plugin = foxes.models.seq_plugins.SeqAnimationOutputPlugin([output])
    algo = _algorithm(plugin)
    payloads, expected = [], []
    monkeypatch.setattr(
        output, "_render", lambda algo, payload, *args: payloads.append(payload)
    )
    with foxes.Engine.new("single", chunk_size_points=2, verbosity=0):
        for fres in algo:
            points = plugin._runs[0][1]
            expected.append(algo.calc_points(fres, points)[FV.WS].to_numpy())
    if selection == []:
        assert payloads == []
    else:
        indices = slice(None) if selection is None else selection
        payload = payloads[0]
        np.testing.assert_array_equal(
            payload["states"], algo.farm_results[FC.STATE][indices]
        )
        np.testing.assert_allclose(
            payload["values"][FV.WS], np.concatenate(expected)[indices]
        )


@pytest.mark.parametrize(
    "outputs,error,match",
    [
        (["unknown"], KeyError, "unknown"),
        (["farm_results"], TypeError, "FlowAnimation"),
    ],
)
def test_invalid_sequential_animation_selection(outputs, error, match):
    algo = _algorithm(foxes.models.seq_plugins.SeqAnimationOutputPlugin(outputs))
    with foxes.Engine.new("single", verbosity=0):
        with pytest.raises(error, match=match):
            list(algo)


@pytest.mark.parametrize("chunk", [0, (1, 0), [0, 2]])
def test_sequential_step_chunk_selection(tmp_path, monkeypatch, chunk):
    output = FlowAnimation(
        out_dir=tmp_path, chunk=chunk, grid_pars={"n_img_points": (2, 2)}
    )
    plugin = foxes.models.seq_plugins.SeqAnimationOutputPlugin([output])
    algo = _algorithm(plugin)
    payloads = []
    monkeypatch.setattr(
        output, "_render", lambda a, payload, *args: payloads.append(payload)
    )
    with foxes.Engine.new("single", chunk_size_points=2, verbosity=0):
        list(algo)
    expected = (
        [0, 2]
        if isinstance(chunk, list)
        else [chunk[0] if isinstance(chunk, tuple) else chunk]
    )
    np.testing.assert_array_equal(
        payloads[0]["states"], algo.farm_results[FC.STATE][expected]
    )


@pytest.mark.parametrize("chunk", [3, (0, 1)])
def test_unavailable_sequential_chunk(tmp_path, chunk):
    output = FlowAnimation(
        out_dir=tmp_path, chunk=chunk, grid_pars={"n_img_points": (2, 2)}
    )
    algo = _algorithm(foxes.models.seq_plugins.SeqAnimationOutputPlugin([output]))
    with foxes.Engine.new("single", verbosity=0):
        with pytest.raises(ValueError, match="unavailable"):
            list(algo)


def test_sequential_turbine_and_multiple_formats(tmp_path):
    outputs = [
        foxes.models.outputs.FlowTurbineAnimation(
            base_name=f"traces{i}.gif",
            out_dir=tmp_path,
            turbines=[1],
            fps=5 / 3,
            grid_pars={"n_img_points": (2, 2)},
            layout_pars={"annotate": 1, "alpha": 0, "title": ""},
        )
        for i in range(2)
    ]
    algo = _algorithm(
        foxes.models.seq_plugins.SeqAnimationOutputPlugin(outputs, debug=True)
    )
    with foxes.Engine.new("single", chunk_size_points=2, verbosity=0):
        list(algo)
    for i in range(2):
        with Image.open(tmp_path / f"traces{i}_WS.gif") as gif:
            assert gif.n_frames == 3
            assert gif.info["duration"] == 600


def test_no_animation_does_not_collect_debug():
    plugin = foxes.models.seq_plugins.SeqAnimationOutputPlugin([], debug=True)
    with foxes.Engine.new("single", verbosity=0):
        list(_algorithm(plugin))
    assert plugin._debug is None


@pytest.mark.parametrize("failure", [False, True])
def test_sequential_animation_finalizes_while_running_and_restores_options(
    tmp_path, monkeypatch, failure
):
    output = FlowAnimation(
        out_dir=tmp_path,
        grid_pars={"n_img_points": (2, 2)},
        plot_pars={"cmap": "viridis"},
    )
    plugin = foxes.models.seq_plugins.SeqAnimationOutputPlugin([output], debug=True)
    original = output.plot_pars
    calls = []

    def render(algo, payload, output_results, generators):
        assert output.running
        assert not hasattr(output, "plot_pars")
        assert output_results[output.var("plot_pars")] is original
        assert len(generators) == 1
        calls.append(payload["states"])
        if failure:
            raise RuntimeError("synthetic renderer failure")

    monkeypatch.setattr(output, "_render", render)
    with foxes.Engine.new("single", chunk_size_points=2, verbosity=0):
        if failure:
            with pytest.raises(RuntimeError, match="synthetic renderer failure"):
                list(_algorithm(plugin))
        else:
            list(_algorithm(plugin))
    assert len(calls) == 1
    assert not output.running
    assert output.plot_pars is original
    assert all(not chunks for _, _, _, chunks in plugin._runs)


def test_empty_sequential_selection_still_uses_output_lifecycle(tmp_path, monkeypatch):
    output = FlowAnimation(
        out_dir=tmp_path, states_isel=[], grid_pars={"n_img_points": (2, 2)}
    )
    plugin = foxes.models.seq_plugins.SeqAnimationOutputPlugin([output])
    collect, finalize = output.collect_results, output.finalize_results
    calls = []

    def collect_results(*args):
        assert output.running
        calls.append("update")
        return collect(*args)

    def finalize_results(*args):
        assert output.running
        calls.append("finalize")
        result = finalize(*args)
        assert set(args[-1]) == {FC.POINT_RESULTS}
        return result

    monkeypatch.setattr(output, "collect_results", collect_results)
    monkeypatch.setattr(output, "finalize_results", finalize_results)
    with foxes.Engine.new("single", chunk_size_points=2, verbosity=0):
        list(_algorithm(plugin))
    assert calls == ["update", "finalize"]
    assert not output.running
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("named", [False, True])
def test_nofig_animation_skips_step_points_and_debug(tmp_path, monkeypatch, named):
    output = FlowAnimation(nofig=True, out_dir=tmp_path)
    plugin = foxes.models.seq_plugins.SeqAnimationOutputPlugin(
        ["create_gif"] if named else [output], debug=True
    )
    algo = _algorithm(plugin)
    if named:
        algo.mbook.outputs["create_gif"] = output

    def forbidden(*args, **kwargs):
        pytest.fail("A nofig Sequential animation initialized or evaluated points")

    monkeypatch.setattr(output, "initialize", forbidden)
    monkeypatch.setattr(algo, "calc_points", forbidden)
    with foxes.Engine.new("single", verbosity=0):
        list(algo)
    assert plugin._debug is None
    assert not list(tmp_path.iterdir())
