"""Unit tests for scheduler configuration in app/services/setup.py."""

from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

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
        assert trigger.timezone == ZoneInfo("Europe/Berlin")


def test_configure_scheduler_uses_zoneinfo_timezones() -> None:
    """Verifies all scheduled jobs use stdlib ZoneInfo timezones."""
    mock_app = MagicMock()
    mock_app.extensions = {"trade_manager": MagicMock()}
    mock_config = MagicMock()
    mock_config.get_db_path.return_value = "data/stocks.db"

    with patch("app.services.setup.BackgroundScheduler") as mock_scheduler_class:
        mock_scheduler = MagicMock()
        mock_scheduler_class.return_value = mock_scheduler

        configure_scheduler(mock_app, mock_config)

        triggers_by_id = {
            call.kwargs["id"]: call.kwargs["trigger"]
            for call in mock_scheduler.add_job.call_args_list
        }
        assert triggers_by_id["market_data_update_ny"].timezone == ZoneInfo(
            "America/New_York"
        )
        for job_id, trigger in triggers_by_id.items():
            if job_id != "market_data_update_ny":
                assert trigger.timezone == ZoneInfo("Europe/Berlin")


def test_configure_scheduler_weekend_maintenance_schedule() -> None:
    """Verifies weekend_maintenance runs Sundays at 02:00 Berlin with max_instances=1."""
    from app.tasks import run_weekend_maintenance

    mock_app = MagicMock()
    mock_app.extensions = {"trade_manager": MagicMock()}
    mock_config = MagicMock()
    mock_config.get_db_path.return_value = "data/stocks.db"

    with patch("app.services.setup.BackgroundScheduler") as mock_scheduler_class:
        mock_scheduler = MagicMock()
        mock_scheduler_class.return_value = mock_scheduler

        configure_scheduler(mock_app, mock_config)

        weekend_calls = [
            call
            for call in mock_scheduler.add_job.call_args_list
            if call.kwargs.get("id") == "weekend_maintenance"
        ]
        assert len(weekend_calls) == 1
        assert weekend_calls[0].kwargs.get("func") is run_weekend_maintenance
        assert weekend_calls[0].kwargs.get("max_instances") == 1
        trigger = weekend_calls[0].kwargs.get("trigger")
        assert trigger is not None
        assert "sun" in str(trigger)
        assert "hour='2'" in str(trigger)
        assert "minute='0'" in str(trigger)
        assert trigger.timezone == ZoneInfo("Europe/Berlin")


def test_configure_scheduler_ny_market_update_runs_at_1805_ny() -> None:
    mock_app = MagicMock()
    mock_app.extensions = {"trade_manager": MagicMock()}
    mock_config = MagicMock()
    mock_config.get_db_path.return_value = "data/stocks.db"

    with patch("app.services.setup.BackgroundScheduler") as mock_scheduler_class:
        mock_scheduler = MagicMock()
        mock_scheduler_class.return_value = mock_scheduler

        configure_scheduler(mock_app, mock_config)

        ny_calls = [
            call
            for call in mock_scheduler.add_job.call_args_list
            if call.kwargs.get("id") == "market_data_update_ny"
        ]
        assert len(ny_calls) == 1
        assert ny_calls[0].kwargs.get("max_instances") == 1
        trigger = ny_calls[0].kwargs.get("trigger")
        assert trigger is not None
        assert "mon-fri" in str(trigger)
        assert "hour='18'" in str(trigger)
        assert "minute='5'" in str(trigger)
        assert trigger.timezone == ZoneInfo("America/New_York")
