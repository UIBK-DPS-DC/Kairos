from unittest.mock import MagicMock

import pytest

import src.main_baseline as main_module


class StopLoop(BaseException):
    """Ends the endless placement loop; BaseException so the worker's handler lets it through."""


def test_failed_placement_skips_cycle_instead_of_exiting(monkeypatch):
    monkeypatch.setattr(main_module, "resolve_config", lambda args: None)
    monkeypatch.setattr(main_module, "_build_onedata_managers", lambda: (MagicMock(), {"uibk": MagicMock()}, "devnull"))
    strategy = MagicMock()
    strategy.apply_placement.side_effect = [TimeoutError("handshake timed out"), None, StopLoop()]
    monkeypatch.setattr(main_module, "Popularity_Baseline", lambda **kwargs: strategy)
    sleeps = []
    monkeypatch.setattr(main_module.time, "sleep", sleeps.append)

    with pytest.raises(StopLoop):
        main_module.main([])

    assert strategy.apply_placement.call_count == 3
    assert sleeps == [60, 60]
