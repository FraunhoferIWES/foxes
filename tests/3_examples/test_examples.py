"""Every documented example runs once with bounded inputs and no display."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import same_color
from matplotlib.dates import date2num
import numpy as np
import pandas as pd
import pytest

import foxes
import foxes.variables as FV
from foxes.config import config
from foxes.utils import load_module


EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
RUNNER = load_module("run_all", EXAMPLES / "run_all.py")


@pytest.mark.parametrize("example", RUNNER.example_dirs(), ids=lambda path: path.name)
def test_example(example, monkeypatch, capsys):
    """Run real scripts/YAML and assert source/process state remains untouched."""
    before = {path.relative_to(example) for path in example.rglob("*")}
    previous_dir, previous_config = Path.cwd(), dict(config)
    figures = plt.get_fignums()

    def forbidden_show(*args, **kwargs):
        pytest.fail("A figure-less example attempted to show a figure")

    monkeypatch.setattr(plt, "show", forbidden_show)
    monkeypatch.setattr(plt, "figure", forbidden_show)
    if example.name == "windio":
        monkeypatch.setitem(sys.modules, "windIO", None)

    if (example / "run.py").is_file() and example.name not in {
        "binned_states",
        "field_data_nc",
        "wake_fields",
    }:

        def forbidden_points(*args, **kwargs):
            pytest.fail("A figure-less example evaluated an image-only point grid")

        monkeypatch.setattr(foxes.algorithms.Downwind, "calc_points", forbidden_points)
    original_algorithm = foxes.core.Algorithm.__init__
    original_engine = foxes.core.Engine.__init__

    def quiet_algorithm(self, *args, **kwargs):
        original_algorithm(self, *args, **kwargs)
        assert self.verbosity == 0

    def quiet_engine(self, *args, **kwargs):
        original_engine(self, *args, **kwargs)
        assert self.verbosity == 0

    monkeypatch.setattr(foxes.core.Algorithm, "__init__", quiet_algorithm)
    monkeypatch.setattr(foxes.core.Engine, "__init__", quiet_engine)
    assert RUNNER.run_example(example, nofig=True, quick=True) == 0
    text = capsys.readouterr().out
    expected = (
        f"Example {example.name}: {' '.join(RUNNER.command(example, quick=True))}\n"
    )
    assert text == expected
    assert Path.cwd() == previous_dir
    assert dict(config) == previous_config
    assert plt.get_fignums() == figures
    assert {path.relative_to(example) for path in example.rglob("*")} == before


def test_timeseries_downwind_and_iterative_match_at_four_decimals(
    monkeypatch, tmp_path
):
    # The middle turbine drops below cut-in while the last one still produces power.
    states = tmp_path / "states.csv"
    layout = tmp_path / "layout.csv"
    times = pd.date_range("2020-01-01", periods=2, freq="h")
    pd.DataFrame({"ws": [4.2, 7.0], "wd": 270.0, "ti": 0.08}, index=times).to_csv(
        states
    )
    pd.DataFrame(
        dict(
            index=range(3),
            label=["A", "B", "C"],
            x=[0.0, 420.0, 840.0],
            y=0.0,
            subfarm="farm",
            cluster="cluster",
        )
    ).to_csv(layout, index=False)

    result_name = "mean_total_farm_results"
    calculate = foxes.algorithms.Downwind.calc_farm
    collected = []

    def collect(self, *args, **kwargs):
        result = calculate(self, *args, **kwargs)
        if isinstance(result, dict) and result_name in result:
            collected.append(result[result_name])
        return result

    monkeypatch.setattr(foxes.algorithms.Downwind, "calc_farm", collect)
    module = RUNNER._load(EXAMPLES / "timeseries" / "run.py")
    options = ["-e", "numpy", "-nf", "-R", "total_results_analysis_mean", "-v", "0"]
    options.extend(["-s", str(states), "-l", str(layout)])
    module.main(options)
    module.main([*options, "--it"])

    downwind, iterative = collected
    assert 0.0 < downwind[FV.EFF].item() < 1.0
    np.testing.assert_array_equal(
        downwind.to_array().values.round(4), iterative.to_array().values.round(4)
    )


def test_yawed_wake_marks_rotors_at_custom_spacing(monkeypatch, tmp_path):
    """Verify visible rotor artists in both flow views of the real example."""
    module = RUNNER._load(EXAMPLES / "yawed_wake" / "run.py")
    shown = []

    def capture(self):
        assert self.show
        ax = plt.gcf().axes[0]
        shown.append(ax)
        plt.close(ax.figure)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(foxes.models.outputs.FlowPlots2D, "_show_figures", capture)
    module.main(["-e", "numpy", "-v", "0", "--deltax", "1200", "--deltay", "250"])

    horizontal, vertical = shown
    assert sum(same_color(line.get_color(), "red") for line in horizontal.lines) == 2
    (rotor,) = vertical.patches
    assert same_color(rotor.get_edgecolor(), "red")
    assert rotor.center[0] == pytest.approx(250)
    assert vertical.get_xlim()[1] < rotor.center[0] < vertical.get_xlim()[0]


@pytest.mark.parametrize(
    "yaw_options, wake_model, wake_frame, deflection",
    [
        ([], "Bastankhah2014_linear_loc_k004", "dyn_wakes", "no_deflection"),
        (["--dynamic_yaw"], "Bastankhah2014_vector_k004", "dyn_wakes", "Jimenez"),
        pytest.param(
            ["--dynamic_yaw", "-r", "grid4"],
            "Bastankhah2014_vector_k004",
            "dyn_wakes",
            "Jimenez",
            id="grid4",
        ),
        (
            ["--dynamic_yaw", "-d", "JimenezPath"],
            "Bastankhah2014_linear_loc_k004",
            "dyn_wakes",
            "JimenezPath",
        ),
        (
            [
                "--dynamic_yaw",
                "-w",
                "Bastankhah2014_linear_loc_k005",
                "-f",
                "straight_mean_wd",
                "-d",
                "JimenezPath",
            ],
            "Bastankhah2014_linear_loc_k005",
            "straight_mean_wd",
            "JimenezPath",
        ),
        (
            ["--yawm", "15"],
            "Bastankhah2014_linear_loc_k004",
            "dyn_wakes",
            "no_deflection",
        ),
    ],
)
def test_dyn_wakes_yaw(
    monkeypatch, tmp_path, yaw_options, wake_model, wake_frame, deflection
):
    """Check yaw in farm results across chunks, with or without the new mode."""
    states = tmp_path / "states.csv"
    times = pd.date_range("2020-01-01", periods=21, freq="10s")
    pd.DataFrame({"ws": 5.0, "wd": 270.0}, index=times).to_csv(states)
    original = foxes.algorithms.Iterative.calc_farm
    collected = []

    def calculate(self, **kwargs):
        assert list(self.wake_models) == [wake_model]
        assert self.wake_frame.name == wake_frame
        assert self.wake_deflection.name == deflection
        results = original(self, **kwargs)
        collected.append(results["farm_results"])
        return results

    monkeypatch.setattr(foxes.algorithms.Iterative, "calc_farm", calculate)
    module = RUNNER._load(EXAMPLES / "dyn_wakes" / "run.py")
    module.main(
        [
            "-s",
            str(states),
            "-S",
            "8",
            "-c",
            "3",
            "-e",
            "numpy",
            "--background0",
            "--fix_ws",
            "--nofig",
            "-v",
            "0",
            *yaw_options,
        ]
    )

    (farm_results,) = collected
    expected = np.zeros((8, 9))
    if "--dynamic_yaw" in yaw_options:
        expected[:, 1] = [0, 30, 0, -30, 0, 30, 0, -30]
    elif "--yawm" in yaw_options:
        expected[:, :3] = 15
    yaw_misalignment = (farm_results[FV.YAW] - farm_results[FV.WD] + 180) % 360 - 180
    np.testing.assert_allclose(yaw_misalignment, expected, atol=1e-8)
    if "--dynamic_yaw" in yaw_options:
        # Turbine 1 is upwind: only the rotor's cosine projection reduces REWS.
        rews = farm_results[FV.REWS].isel(turbine=1)
        np.testing.assert_allclose(rews, 5.0 * np.cos(np.deg2rad(expected[:, 1])))


@pytest.mark.parametrize("example", ["dyn_wakes", "timelines"])
@pytest.mark.parametrize(
    "options, turbines",
    [
        ([], [1, 4, 7]),
        (["--n_turbines", "1"], [0]),
        (["--results", "farm_results_P"], [1, 4, 7]),
        (["--max_state", "1"], [1, 4, 7]),
        (["--nofig"], []),
        (["--outputs", "state_turbine_table"], []),
    ],
)
def test_dynamic_examples_plot_rews_without_animation(
    monkeypatch, example, options, turbines
):
    """Check the standalone plot against the example's collected farm results."""
    module = RUNNER._load(EXAMPLES / example / "run.py")
    plotted = []
    collected = []
    calc_farm = foxes.algorithms.Iterative.calc_farm

    def collect(self, *args, **kwargs):
        results = calc_farm(self, *args, **kwargs)
        if "--results" in options:
            assert FV.REWS not in results["farm_results"]
        collected.append(next(data for data in results.values() if FV.REWS in data))
        return results

    def capture(self):
        assert self.show
        ax = plt.gcf().axes[0]
        plotted.extend(ax.lines)
        plt.close(ax.figure)

    monkeypatch.setattr(foxes.algorithms.Iterative, "calc_farm", collect)
    monkeypatch.setattr(foxes.models.outputs.StateTurbinePlot, "_show_figures", capture)
    module.main(["-e", "numpy", "-S", "5", "-c", "2", "-v", "0", *options])

    (farm_results,) = collected
    assert [line.get_label() for line in plotted] == [f"Turbine {i}" for i in turbines]
    for line, turbine in zip(plotted, turbines, strict=True):
        np.testing.assert_array_equal(
            line.get_xdata(), np.arange(farm_results.sizes["state"])
        )
        np.testing.assert_allclose(
            line.get_ydata(), farm_results[FV.REWS].isel(turbine=turbine)
        )


@pytest.mark.parametrize("example", ["dyn_wakes", "timelines"])
def test_dynamic_example_animation_retains_wake_deflection(monkeypatch, example):
    """Compare numerical animation frames against full and undeflected results."""
    animation = foxes.models.outputs.FlowTurbineAnimation
    frames = []

    def points(self, algo):
        x, y = algo.farm.turbines[1].xy
        xx, yy = np.meshgrid(
            x + np.arange(250.0, 1251.0, 100.0),
            y + np.arange(-400.0, 401.0, 50.0),
        )
        return np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, 90.0)))

    def capture(self, algo, payload, output_results, extra_generators):
        frames.append(payload["values"][FV.WS])

    monkeypatch.setattr(animation, "get_calc_points", points)
    monkeypatch.setattr(animation, "_render", capture)
    module = RUNNER._load(EXAMPLES / example / "run.py")
    options = [
        "--dynamic_yaw",
        "-e",
        "numpy",
        "-S",
        "32",
        "-mit",
        "4",
        "-o",
        "create_turbine_mp4",
        "-v0",
    ]

    # The comparison must detect an actual change in the plotted wind speeds.
    module.main([*options, "-R", "farm_results_all"])
    module.main([*options, "-R", "farm_results_all", "-d", "no_deflection"])
    module.main(options)
    module.main([*options, "-R", "farm_results_default"])
    module.main([*options, "-R", "farm_results_P"])
    deflected, undeflected, default, named_default, restricted = frames
    assert np.max(np.abs(deflected - undeflected)) > 0.1
    for actual in (default, named_default, restricted):
        np.testing.assert_allclose(actual, deflected, atol=1e-10, rtol=0)

    # Power-only results must also work without prescribed yaw.
    module.main([*options[1:], "-R", "farm_results_P"])
    assert frames[-1].shape == default.shape
    assert np.isfinite(frames[-1]).all()


def test_sequential_example_plots_accumulated_rews(monkeypatch):
    """Plot accumulated iterator data independently of the reporting fields."""
    traces = []
    plotted = []
    iteration = foxes.algorithms.Sequential.__next__

    def collect(self):
        result = iteration(self)
        traces.append(result[FV.REWS].to_numpy().copy())
        return result

    def capture(self):
        ax = plt.gcf().axes[0]
        plotted.extend(ax.lines)
        plt.close(ax.figure)

    monkeypatch.setattr(foxes.algorithms.Sequential, "__next__", collect)
    monkeypatch.setattr(foxes.models.outputs.StateTurbinePlot, "_show_figures", capture)
    module = RUNNER._load(EXAMPLES / "sequential" / "run.py")
    options = ["--start-state", "0", "--n_turbines", "4", "--dynamic_yaw"]
    module.main(["-e", "numpy", "-S", "4", "-R", "farm_results_P", "-v0", *options])
    expected = np.concatenate(traces, axis=0)
    (line,) = plotted
    assert line.get_label() == "Turbine 1"
    np.testing.assert_array_equal(line.get_xdata(), np.arange(4))
    np.testing.assert_allclose(line.get_ydata(), expected[:, 1])


@pytest.mark.parametrize(
    "selection",
    [
        ["-R", "farm_results_P"],
        ["-R", "farm_results_P", "state_turbine_plot", "-o", "farm_results_P"],
    ],
    ids=["default-plot", "plot-as-result"],
)
def test_sequential_yawcontroller_compares_wind_and_yaw_on_timestamps(
    monkeypatch, selection
):
    """Compare the plot with the angles from the real iterator."""
    steps = []
    plots = []
    iteration = foxes.algorithms.Sequential.__next__

    def collect(self):
        result = iteration(self)
        steps.append(result[[FV.WD, FV.YAW]].copy(deep=True))
        return result

    monkeypatch.setattr(foxes.algorithms.Sequential, "__next__", collect)
    monkeypatch.setattr(plt, "show", lambda: plots.append(plt.gcf().axes[0]))
    module = RUNNER._load(EXAMPLES / "sequential_yawcontroller" / "run.py")
    module.main(["-e", "numpy", "-S", "4", "-v0", "-ym", "6", "-yr", "0.2", *selection])

    (ax,) = plots
    assert ax.get_xlabel() == "Time step"
    assert ax.get_ylabel() == "Degrees"
    assert ax.get_title() == "max_yawm = 6.0 deg, max_yaw_rate = 0.2 deg/s"
    times = date2num(np.concatenate([step["state"].to_numpy() for step in steps]))
    assert len(ax.lines) == len(ax.collections) == 2
    for turbine, (line, markers) in enumerate(
        zip(ax.lines, ax.collections, strict=True)
    ):
        wd = np.concatenate([step[FV.WD].isel(turbine=turbine) for step in steps])
        yaw = np.concatenate([step[FV.YAW].isel(turbine=turbine) for step in steps])
        assert line.get_label() == f"WD turbine {turbine}"
        assert markers.get_label() == f"YAW turbine {turbine}"
        np.testing.assert_allclose(
            line.get_xdata(orig=False), times, atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(line.get_ydata(), wd)
        np.testing.assert_allclose(
            markers.get_offsets()[:, 0], times, atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(markers.get_offsets()[:, 1], yaw)


@pytest.mark.parametrize(
    "options, message",
    [(["--n_turbines", "1"], "at least 4"), (["--yawm", "15"], "not allowed with")],
)
def test_dyn_wakes_rejects_invalid_dynamic_yaw(capsys, options, message):
    """Report invalid layouts and conflicting yaw modes before calculation."""
    module = RUNNER._load(EXAMPLES / "dyn_wakes" / "run.py")
    with pytest.raises(SystemExit) as exc:
        module.main(["--dynamic_yaw", *options])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "missing",
    ["ICON_DREAM/*.nc", "eww.csv", "power_curves/*.csv", None],
)
def test_icon_dream_normal_inputs(tmp_path, monkeypatch, capsys, missing):
    """Skip and continue for each absent input, but run when all are present."""
    icon_dream = tmp_path / "icon_dream"
    icon_dream.mkdir()
    (icon_dream / "README.md").write_text(
        (EXAMPLES / "icon_dream" / "README.md").read_text()
    )
    (icon_dream / "run.py").write_text("def main(args):\n    print('ICON ran')\n")
    for pattern, filename in (
        ("ICON_DREAM/*.nc", "ICON_DREAM/baltic.nc"),
        ("eww.csv", "eww.csv"),
        ("power_curves/*.csv", "power_curves/turbine.csv"),
    ):
        path = icon_dream / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if pattern != missing:
            path.touch()

    following = tmp_path / "quickstart"
    following.mkdir()
    (following / "README.md").write_text("<!-- run-all: python run.py -->\n")
    (following / "run.py").write_text("def main(args):\n    print('Next ran')\n")
    monkeypatch.setattr(RUNNER, "example_dirs", lambda: [icon_dream, following])

    RUNNER.main(["--nofig"])

    lines = capsys.readouterr().out.splitlines()
    assert "[1] Example quickstart: python run.py" in lines
    assert "Next ran" in lines
    if missing is None:
        assert "ICON ran" in lines
        assert lines[-1] == "Examples OK: 2 run once each."
    else:
        assert lines[0] == f"[0] Skipping example icon_dream: missing {missing}"
        assert "ICON ran" not in lines
        assert lines[-1] == "Examples OK: 1 run once each. 1 skipped."


def test_timeseries_slurm_is_skipped_before_loading(monkeypatch, capsys):
    """Normal aggregate runs never import the Slurm tutorial or start its engine."""

    def forbidden_load(*args):
        pytest.fail("The runner attempted to load the Slurm tutorial")

    monkeypatch.setattr(RUNNER, "_load", forbidden_load)
    RUNNER.main(["--include", "timeseries_slurm", "--nofig"])

    assert capsys.readouterr().out.splitlines() == [
        "[0] Skipping example timeseries_slurm: "
        "Slurm jobs require a configured cluster; run run.py directly",
        "Examples OK: 0 run once each. 1 skipped.",
    ]


def test_windio_normal_mode_skips_missing_loader(monkeypatch, capsys):
    """Report a normal WindIO run as skipped when its loader is absent."""
    monkeypatch.setitem(sys.modules, "windIO", None)

    RUNNER.main(["--include", "windio", "--nofig"])

    assert capsys.readouterr().out.splitlines() == [
        "[0] Skipping example windio: missing optional dependency windIO",
        "Examples OK: 0 run once each. 1 skipped.",
    ]


@pytest.mark.parametrize("roundtrip", [False, True])
def test_binned_states_only_runs_selected_outputs(monkeypatch, roundtrip):
    """Keep automatic support plots out of reduction and artifact workflows."""
    processed = []
    original = foxes.algorithms.Downwind.calc_outputs

    def process(self, *, outputs, **kwargs):
        assert outputs == "rose_plot"
        processed.append(outputs)
        return original(self, outputs=outputs, **kwargs)

    monkeypatch.setattr(foxes.algorithms.Downwind, "calc_outputs", process)
    with RUNNER.isolated_example(EXAMPLES / "binned_states", nofig=True) as work:
        RUNNER._load(EXAMPLES / "_quick_inputs.py").prepare_inputs(
            work, "binned_states"
        )
        options = ["-e", "numpy", "-d", "2", "-b", "2", "-v", "0"]
        if roundtrip:
            options.extend(["--write-nc", "binned.nc", "--read-nc", "binned.nc"])
        RUNNER._load(work / "run.py").main(options)
        assert processed == ["rose_plot"]
        if roundtrip:
            assert (work / "binned.nc").is_file()
