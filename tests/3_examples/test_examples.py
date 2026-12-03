"""Every documented example runs once with bounded inputs and no display."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import same_color
import pytest

import foxes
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
    assert "Next ran" in lines
    if missing is None:
        assert "ICON ran" in lines
        assert lines[-1] == "Examples OK: 2 run once each."
    else:
        assert lines[0] == f"Skipping example icon_dream: missing {missing}"
        assert "ICON ran" not in lines
        assert lines[-1] == "Examples OK: 1 run once each. 1 skipped."


def test_timeseries_slurm_is_skipped_before_loading(monkeypatch, capsys):
    """Normal aggregate runs never import the Slurm tutorial or start its engine."""

    def forbidden_load(*args):
        pytest.fail("The runner attempted to load the Slurm tutorial")

    monkeypatch.setattr(RUNNER, "_load", forbidden_load)
    RUNNER.main(["--include", "timeseries_slurm", "--nofig"])

    assert capsys.readouterr().out.splitlines() == [
        "Skipping example timeseries_slurm: "
        "Slurm jobs require a configured cluster; run run.py directly",
        "Examples OK: 0 run once each. 1 skipped.",
    ]


def test_windio_normal_mode_skips_missing_loader(monkeypatch, capsys):
    """Report a normal WindIO run as skipped when its loader is absent."""
    monkeypatch.setitem(sys.modules, "windIO", None)

    RUNNER.main(["--include", "windio", "--nofig"])

    assert capsys.readouterr().out.splitlines() == [
        "Skipping example windio: missing optional dependency windIO",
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
