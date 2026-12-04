"""Unit tests for scheduler configuration in app/services/setup.py."""

from unittest.mock import MagicMock, patch

from app.services.setup import configure_scheduler


def test_configure_scheduler_morning_pipeline_schedule() -> None:
    """Verifies that morning_eod_pipeline is scheduled mon-sat with max_instances=1."""
    mock_app = MagicMock()
    mock_tm = MagicMock()
    mock_app.extensions = {"trade_manager": mock_tm}
    mock_config = MagicMock()
    mock_config.get_db_path.return_value = "data/stocks.db"

    with patch("app.services.setup.BackgroundScheduler") as mock_scheduler_class:
        mock_scheduler = MagicMock()
        mock_scheduler_class.return_value = mock_scheduler

        configure_scheduler(mock_app, mock_config)

        pipeline_calls = [
            call
            for call in mock_scheduler.add_job.call_args_list
            if call.kwargs.get("id") == "morning_eod_pipeline"
        ]
        assert len(pipeline_calls) == 1
        assert pipeline_calls[0].kwargs.get("max_instances") == 1
        trigger = pipeline_calls[0].kwargs.get("trigger")
        assert trigger is not None
        assert "mon-sat" in str(trigger)
        assert "hour='7'" in str(trigger)
        assert "minute='0'" in str(trigger)
        assert "sun" not in str(trigger.fields[4])
