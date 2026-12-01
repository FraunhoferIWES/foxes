from types import SimpleNamespace
import pytest

import foxes.constants as FC
from foxes.core.engine import _Calculation
from foxes.engines.default import DefaultEngine


class _Algo:
    def __init__(self, n_states, n_turbines):
        self.n_states = n_states
        self.n_turbines = n_turbines
        self.chunk_store = {}

    def reset_chunk_store(self, chunk_store=None):
        previous = self.chunk_store
        self.chunk_store = {} if chunk_store is None else chunk_store
        return previous


class _FakeDelegatedEngine:
    def __init__(self, engine_type):
        self.engine_type = engine_type
        self.entered = False
        self.called = []

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *args):
        self.entered = False

    def submit(self, f, *args, **kwargs):
        self.called.append(("submit", self.engine_type))
        return ("submit", self.engine_type)

    def future_is_done(self, future):
        self.called.append(("future_is_done", self.engine_type))
        return True

    def await_result(self, future):
        self.called.append(("await_result", self.engine_type))
        return ("await_result", self.engine_type)

    def map(self, func, inputs, *args, **kwargs):
        self.called.append(("map", self.engine_type))
        return [func(i, *args, **kwargs) for i in inputs]

    def _create_calculation(self, chunk_store):
        return _Calculation(chunk_store=chunk_store)

    def _run_calculation(
        self, calculation, algo, model, collected_results, *args, **kwargs
    ):
        self.called.append(("run_calculation", self.engine_type))
        calculation.n_chunks_states = calculation.n_chunks_targets = 1
        collected_results["backend"] = self.engine_type
        return collected_results

    def _cleanup_calculation(self, calculation, failed):
        self.called.append(("cleanup", failed))


class _GuardedFakeDelegatedEngine(_FakeDelegatedEngine):
    def __init__(self, engine_type, state):
        super().__init__(engine_type)
        self.state = state

    def __enter__(self):
        if self.state["current"] is not None:
            raise ValueError(
                f"Cannot enter engine '{self.engine_type}', "
                f"since engine already set to '{self.state['current']}'"
            )
        self.state["current"] = self.engine_type
        return super().__enter__()

    def __exit__(self, *args):
        super().__exit__(*args)
        self.state["current"] = None


def test_default_engine_selects_single_vs_process_by_condition():
    eng = DefaultEngine(n_procs=2, verbosity=0)

    assert eng._select_engine_name() == "process"

    small_algo = _Algo(n_states=10, n_turbines=10)
    assert eng._select_engine_name(algo=small_algo, point_data=None) == "single"

    large_algo = _Algo(n_states=1000, n_turbines=10)
    assert eng._select_engine_name(algo=large_algo, point_data=None) == "process"

    point_data = SimpleNamespace(sizes={FC.TARGET: 2000})
    assert eng._select_engine_name(algo=small_algo, point_data=point_data) == "process"


@pytest.mark.parametrize("delegate", ["single", "process"])
@pytest.mark.parametrize(
    "progress_label", [None, "Downwind.calc_farm", "Downwind.calc_points"]
)
def test_default_engine_run_calculation_uses_selected_engine(
    monkeypatch, delegate, progress_label
):
    selected = []
    labels = []

    class LabelEngine(_FakeDelegatedEngine):
        def _run_calculation(self, *args, **kwargs):
            labels.append(kwargs["progress_label"])
            return super()._run_calculation(*args, **kwargs)

    def _fake_new(engine_type, *args, **kwargs):
        selected.append(engine_type)
        return LabelEngine(engine_type)

    monkeypatch.setattr("foxes.engines.default.Engine.new", _fake_new)

    eng = DefaultEngine(n_procs=2, verbosity=0)
    monkeypatch.setattr(eng, "_select_engine_name", lambda **kwargs: delegate)

    algo = _Algo(n_states=10, n_turbines=10)
    result = eng.run_calculation(
        algo, object(), object(), point_data=None, progress_label=progress_label
    )

    assert result == {"backend": delegate}
    assert selected == [delegate]
    assert labels == [progress_label]


def test_default_engine_non_calc_methods_fallback_to_process(monkeypatch):
    selected = []

    def _fake_new(engine_type, *args, **kwargs):
        selected.append(engine_type)
        return _FakeDelegatedEngine(engine_type)

    monkeypatch.setattr("foxes.engines.default.Engine.new", _fake_new)

    eng = DefaultEngine(n_procs=2, verbosity=0)

    assert eng.submit(lambda: 1) == ("submit", "process")
    assert eng.future_is_done(object()) is True
    assert eng.await_result(object()) == ("await_result", "process")
    assert eng.map(lambda x: x + 1, [1, 2, 3]) == [2, 3, 4]
    assert selected == ["process", "process", "process", "process"]


def test_default_engine_run_single_with_active_delegate_process(monkeypatch):
    selected = []
    state = {"current": None}

    def _fake_new(engine_type, *args, **kwargs):
        selected.append(engine_type)
        return _GuardedFakeDelegatedEngine(engine_type, state)

    monkeypatch.setattr("foxes.engines.default.Engine.new", _fake_new)

    eng = DefaultEngine(n_procs=2, verbosity=0)
    monkeypatch.setattr(eng, "_select_engine_name", lambda **kwargs: "single")

    algo = _Algo(n_states=10, n_turbines=10)

    with eng:
        assert state["current"] == "process"
        result = eng.run_calculation(algo, object(), object(), point_data=None)
        assert result == {"backend": "single"}
        assert state["current"] == "process"

    assert state["current"] is None
    assert selected == ["process", "single"]
