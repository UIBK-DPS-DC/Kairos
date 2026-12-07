from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import src.main as main_module


class StopLoop(Exception):
    """Ends the endless placement loop after its first cycle."""


@pytest.fixture
def first_cycle(monkeypatch):
    """Runs main() for one placement cycle and returns the arguments of that cycle."""
    monkeypatch.setattr(main_module, "resolve_config", lambda args: SimpleNamespace(prometheus_host="", lookback_minutes=5))
    monkeypatch.setattr(main_module, "setup_database_manager", lambda config: MagicMock())
    monkeypatch.setattr(main_module, "_build_onedata_managers", lambda: (MagicMock(), {"uibk": MagicMock()}, "devnull"))
    monkeypatch.setattr(main_module, "run_monitoring_ingestion", lambda *args: 0)
    monkeypatch.setattr(main_module, "run_prediction", lambda db_manager: [])
    monkeypatch.setattr(main_module, "print_predictions", lambda predictions: None)
    monkeypatch.setattr(main_module, "network_config_from_env", lambda: SimpleNamespace(pairwise_read_latency_ms={}))
    listener_class = MagicMock()
    monkeypatch.setattr(main_module, "InterruptListener", listener_class)
    cycles = []

    def run_placement_strategy(**kwargs):
        cycles.append(kwargs)
        raise StopLoop

    monkeypatch.setattr(main_module, "run_placement_strategy", run_placement_strategy)

    def run(level):
        monkeypatch.setenv("OPTIMIZATION_LEVEL", level)
        with pytest.raises(SystemExit):
            main_module.main([])
        return listener_class, cycles[0]

    return run


@pytest.mark.unit
def test_dag_level_opens_no_zenoh_session(first_cycle):
    listener_class, cycle = first_cycle("dag")
    listener_class.assert_not_called()
    assert cycle["interrupt_listener"] is None
    assert cycle["optimization_level"] == "dag"


@pytest.mark.unit
def test_task_level_listens_for_interrupts_across_cycles(first_cycle):
    listener_class, cycle = first_cycle("task")
    listener_class.return_value.start.assert_called_once()
    assert cycle["interrupt_listener"] is listener_class.return_value.start.return_value
    assert cycle["optimization_level"] == "task"
