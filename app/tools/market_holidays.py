import datetime
import logging
import threading
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

logger = logging.getLogger(__name__)


class MarketHolidayChecker:
    """
    Singleton class to load public holidays from a YAML file and provide check methods.
    Thread-safe implementation.
    """

    _instance: "MarketHolidayChecker | None" = None
    _initialized: bool = False
    _lock = threading.Lock()
    EXPIRY_WARNING_HORIZON_DAYS: int = 90
    US_MARKET_TIMEZONE: str = "America/New_York"

    def __new__(cls, *args: object, **kwargs: object) -> "MarketHolidayChecker":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, yaml_path: str | Path | None = None) -> None:
        """
        Initialize the MarketHolidayChecker.

        Args:
            yaml_path: Optional path to the holidays.yaml file.
                       If None, attempts to locate it relative to this file.
        """
        with self._lock:
            if self._initialized:
                return

            logger.debug("Initializing MarketHolidayChecker...")

            self._holidays: dict[datetime.date, str] = {}

            # Determine path if not provided
            if yaml_path is None:
                # Assuming app/tools/market_holidays.py -> ../../data/holidays.yaml
                current_dir = Path(__file__).resolve().parent
                project_root = current_dir.parent.parent
                self.yaml_path = project_root / "data" / "holidays.yaml"
            else:
                self.yaml_path = Path(yaml_path)

            self._load_holidays()
            self._warn_if_expiring_soon()
            self._initialized = True

            logger.debug(
                "✓ MarketHolidayChecker initialized with %d holidays",
                len(self._holidays),
            )

    def _load_holidays(self) -> None:
        """Loads holidays from the YAML file into memory."""
        try:
            if not self.yaml_path.exists():
                logger.error("Holidays file not found at: %s", self.yaml_path)
                raise FileNotFoundError(
                    f"Critical: Holidays configuration file missing at {self.yaml_path}"
                )

            with open(self.yaml_path, encoding="utf-8") as f:
                raw_data = yaml.safe_load(f)

            if not isinstance(raw_data, dict) or "holidays" not in raw_data:
                logger.warning("Holidays file is empty or missing 'holidays' key")
                return

            holidays_dict = raw_data.get("holidays")
            if not isinstance(holidays_dict, dict):
                return

            for date_string, holiday_name in holidays_dict.items():
                try:
                    date_object = datetime.datetime.strptime(
                        str(date_string), "%Y-%m-%d"
                    ).date()
                    self._holidays[date_object] = str(holiday_name)
                except ValueError as error:
                    logger.warning(
                        "Invalid date format in holidays file for '%s': %s",
                        date_string,
                        error,
                    )

        except Exception as e:
            logger.critical("Failed to load market holidays: %s", e)
            raise

    def get_latest_holiday_date(self) -> datetime.date | None:
        """Returns the latest configured holiday date, or None if empty."""
        if not self._holidays:
            return None
        return max(self._holidays)

    def is_expiring_soon(
        self,
        reference_date: datetime.date,
        *,
        horizon_days: int = EXPIRY_WARNING_HORIZON_DAYS,
    ) -> bool:
        """Returns True if the calendar is empty or ends within horizon_days."""
        latest_holiday = self.get_latest_holiday_date()
        if latest_holiday is None:
            return True
        return (latest_holiday - reference_date).days < horizon_days

    def _warn_if_expiring_soon(
        self, reference_date: datetime.date | None = None
    ) -> None:
        """Logs a startup warning when the configured holiday horizon is nearly exhausted."""
        today = (
            reference_date
            if reference_date is not None
            else datetime.datetime.now(ZoneInfo(self.US_MARKET_TIMEZONE)).date()
        )
        latest_holiday = self.get_latest_holiday_date()
        if latest_holiday is None:
            logger.warning(
                "Holiday calendar %s contains no holidays; "
                "run scripts/update_holidays.py to populate.",
                self.yaml_path,
            )
            return

        remaining_days = (latest_holiday - today).days
        if remaining_days < self.EXPIRY_WARNING_HORIZON_DAYS:
            logger.warning(
                "Holiday calendar %s expires soon (latest date: %s, %d days remaining). "
                "Run scripts/update_holidays.py to extend.",
                self.yaml_path,
                latest_holiday,
                remaining_days,
            )

    def is_holiday(self, date_check: datetime.date | str) -> bool:
        """
        Check if the given date is a public holiday.

        Args:
            date_check: datetime.date object or string in 'YYYY-MM-DD' format.

        Returns:
            bool: True if it is a holiday, False otherwise.
        """
        date_obj = self._parse_date(date_check)
        return date_obj in self._holidays

    def get_holiday_name(self, date_check: datetime.date | str) -> str | None:
        """
        Get the name of the holiday if the date is a holiday.

        Args:
            date_check: datetime.date object or string in 'YYYY-MM-DD' format.

        Returns:
            str | None: The name of the holiday, or None if not a holiday.
        """
        date_obj = self._parse_date(date_check)
        return self._holidays.get(date_obj)

    def _parse_date(self, date_check: datetime.date | str) -> datetime.date:
        """Helper to ensure we have a datetime.date object."""
        if isinstance(date_check, datetime.datetime):
            return date_check.date()
        if isinstance(date_check, datetime.date):
            return date_check
        if hasattr(date_check, "date"):
            res = date_check.date()
            if isinstance(res, datetime.date):
                return res
        if isinstance(date_check, str):
            try:
                return datetime.datetime.strptime(date_check, "%Y-%m-%d").date()
            except ValueError as err:
                logger.error("Invalid date string format: %s", date_check)
                raise ValueError(
                    f"Invalid date string provided: {date_check}. Expected YYYY-MM-DD."
                ) from err
        raise TypeError(f"Unsupported date type: {type(date_check)}")


if __name__ == "__main__":
    # Simple test
    checker = MarketHolidayChecker()
    test_date = "2025-12-25"
    if checker.is_holiday(test_date):
        logger.info(
            "%s is a holiday: %s", test_date, checker.get_holiday_name(test_date)
        )
    else:
        logger.info("%s is NOT a holiday", test_date)
