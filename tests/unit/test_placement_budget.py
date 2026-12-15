from unittest.mock import MagicMock

import pytest

from src.runtime import object_access_pipeline as pipeline


def _placement_call(monkeypatch):
    strategy = MagicMock()
    monkeypatch.setattr(pipeline, "Kairos", lambda **kwargs: strategy)
    monkeypatch.setattr(
        pipeline,
        "_load_airflow_settings",
        lambda: {"airflow_username": "u", "airflow_password": "p", "airflow_api_service": "a"},
    )
    monkeypatch.setattr(pipeline, "build_kairos_dags", lambda *args: [MagicMock(dag_id="dag")])
    pipeline.run_placement_strategy(
        provider_managers={}, zone_manager=MagicMock(), onedata_manager=MagicMock(),
        db_manager=MagicMock(), devnull_id="devnull", optimization_level="task",
    )
    return strategy.apply_placement.call_args.kwargs


@pytest.mark.unit
def test_budget_is_unlimited_with_one_eviction_by_default(monkeypatch):
    monkeypatch.delenv("KAIROS_HORIZON_COST_BUDGET", raising=False)
    monkeypatch.delenv("KAIROS_EVICTIONS_PER_HORIZON", raising=False)
    call = _placement_call(monkeypatch)
    assert call["horizon_cost_budget"] == float("inf")
    assert call["number_of_least_popular_to_evict"] == 1


@pytest.mark.unit
def test_budget_and_evictions_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("KAIROS_HORIZON_COST_BUDGET", "1.2e-07")
    monkeypatch.setenv("KAIROS_EVICTIONS_PER_HORIZON", "0")
    call = _placement_call(monkeypatch)
    assert call["horizon_cost_budget"] == pytest.approx(1.2e-07)
    assert call["number_of_least_popular_to_evict"] == 0
