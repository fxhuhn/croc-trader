import logging
import os
import secrets
import sys
import warnings
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

import yaml
from dotenv import load_dotenv

from .const import STRATEGY_ALIASES, Strategies, resolve_strategy_enum

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "settings.yaml"

# Logger Setup (No basicConfig side-effect)
logger = logging.getLogger("Config")

load_dotenv()


# ---------------------------------------------------------
# Defaults (Constants for robustness)
# ---------------------------------------------------------

DEFAULT_DB_FILES = {
    "signals": "signals.db",
    "stocks": "stocks.db",
    "strategies": "strategies.db",
    "strategy_yaml": "croc-strategie.yaml",
    "exchange_mapping": "symbol_exchange.json",
    "stats_import": "croc_statistik.csv",
    "ranking_yaml": "ranking_2026.yaml",  # Deprecated: legacy CrocSetupStrategy only
    "holidays_yaml": "holidays.yaml",
    "trading": "../tws/data/trading.db",
}

DEFAULT_DB_FOLDERS = {"orders": "orders"}


# ---------------------------------------------------------
# Part 1: Nested Configuration Dataclasses
# ---------------------------------------------------------


@dataclass
class DatabaseConfig:
    """Manages paths to databases and data files."""

    base_folder: str = "data"
    files: dict[str, str] = field(default_factory=DEFAULT_DB_FILES.copy)
    folders: dict[str, str] = field(default_factory=DEFAULT_DB_FOLDERS.copy)


@dataclass(frozen=True)
class WebserverConfig:
    """Web server binding configuration."""

    host: str = "127.0.0.1"
    port: int = 5000
    debug: bool = False


@dataclass(frozen=True)
class LoggingConfig:
    """Logging output configuration."""

    base_folder: str = "logs"
    file_name: str = "croc-trader.log"
    level: str = "info"


@dataclass(frozen=True)
class WebhookWorkerConfig:
    """Webhook worker pool configuration."""

    size: int = 40
    timeout: int = 5


@dataclass(frozen=True)
class SecurityConfig:
    """IP whitelist and access control configuration."""

    mode: str = "warning"
    whitelist: tuple[str, ...] = ()


@dataclass(frozen=True)
class TelegramConfig:
    """Telegram notification bot configuration."""

    token: str = ""
    chat_id: str = ""
    enabled: bool = False


@dataclass(frozen=True)
class MCPConfig:
    """Model Context Protocol (MCP) server configuration."""

    enabled: bool = False


_ZERO_DECIMAL = Decimal("0")


def _to_config_decimal(value: object, default: Decimal = _ZERO_DECIMAL) -> Decimal:
    """Normalizes a numeric configuration value to a finite Decimal."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, Decimal):
        return value if value.is_finite() else default
    try:
        parsed = Decimal(str(value).strip())
    except InvalidOperation:
        return default
    return parsed if parsed.is_finite() else default


type RegimeModeSetting = Literal["qqq_only", "combined", "breadth_only", "none"]
_VALID_REGIME_MODES: frozenset[str] = frozenset(
    {"qqq_only", "combined", "breadth_only", "none"}
)


def _normalize_regime_mode(value: object) -> RegimeModeSetting:
    """Normalizes and validates a regime_mode setting with safe fallback to 'combined'."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _VALID_REGIME_MODES:
            return cast(RegimeModeSetting, normalized)
    logger.warning(
        "Invalid regime_mode '%s' in configuration; falling back to 'combined'.",
        value,
    )
    return "combined"


def _normalize_max_slots(value: Any) -> int | None:
    """Validates an optional positive integer max_slots setting."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        logger.warning(
            "Invalid max_slots value '%s' in settings.yaml; falling back to default.",
            value,
        )
        return None
    if parsed <= 0:
        logger.warning(
            "Non-positive max_slots value '%s' in settings.yaml; falling back to default.",
            value,
        )
        return None
    return parsed


@dataclass(frozen=True)
class PortfolioStrategyConfig:
    """Sizing and optional regime-filter parameters for a single strategy."""

    budget: Decimal = _ZERO_DECIMAL
    risk_amount: Decimal = _ZERO_DECIMAL
    market_filter_enabled: bool = True
    regime_mode: RegimeModeSetting = "combined"
    max_slots: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "budget", _to_config_decimal(self.budget))
        object.__setattr__(self, "risk_amount", _to_config_decimal(self.risk_amount))
        object.__setattr__(
            self, "market_filter_enabled", bool(self.market_filter_enabled)
        )
        object.__setattr__(
            self, "regime_mode", _normalize_regime_mode(self.regime_mode)
        )
        object.__setattr__(self, "max_slots", _normalize_max_slots(self.max_slots))


@dataclass(frozen=True)
class PortfolioConfig:
    """Central sizing configuration for all strategies."""

    dip_buyer: PortfolioStrategyConfig = field(
        default_factory=lambda: PortfolioStrategyConfig(budget=Decimal("2500"))
    )
    turnover_timing: PortfolioStrategyConfig = field(
        default_factory=lambda: PortfolioStrategyConfig(budget=Decimal("2500"))
    )
    turnover_timing_0_5: PortfolioStrategyConfig | None = None
    turnover_timing_1_0: PortfolioStrategyConfig | None = None
    two_percent: PortfolioStrategyConfig = field(
        default_factory=lambda: PortfolioStrategyConfig(budget=Decimal("2000"))
    )
    ndx_momentum: PortfolioStrategyConfig = field(
        default_factory=lambda: PortfolioStrategyConfig(budget=Decimal("10000"))
    )
    tgim: PortfolioStrategyConfig = field(
        default_factory=lambda: PortfolioStrategyConfig(budget=Decimal("10000"))
    )
    bridge_scout: PortfolioStrategyConfig = field(
        default_factory=lambda: PortfolioStrategyConfig(budget=Decimal("10000"))
    )
    bounce_bandit: PortfolioStrategyConfig = field(
        default_factory=lambda: PortfolioStrategyConfig(budget=Decimal("10000"))
    )
    croc_setup: PortfolioStrategyConfig = field(
        default_factory=lambda: PortfolioStrategyConfig(risk_amount=Decimal("100"))
    )
    hold_target: PortfolioStrategyConfig = field(
        default_factory=lambda: PortfolioStrategyConfig(risk_amount=Decimal("100"))
    )
    split_target: PortfolioStrategyConfig = field(
        default_factory=lambda: PortfolioStrategyConfig(risk_amount=Decimal("100"))
    )
    wounded_bull_sprint: PortfolioStrategyConfig = field(
        default_factory=lambda: PortfolioStrategyConfig(budget=Decimal("10000"))
    )
    ikarus_fade: PortfolioStrategyConfig = field(
        default_factory=lambda: PortfolioStrategyConfig(budget=Decimal("10000"))
    )
    anchor_rui: PortfolioStrategyConfig = field(
        default_factory=lambda: PortfolioStrategyConfig(budget=Decimal("6666.67"))
    )

    def _resolve_turnover_config(
        self, strategy_key: str, normalized_key: str
    ) -> PortfolioStrategyConfig | None:
        """Resolves Turnover Timing variant configs with fallback to base turnover_timing."""
        resolved = resolve_strategy_enum(strategy_key)
        if (
            resolved == Strategies.TurnOverTiming_05
            or normalized_key == "turnover_timing_0_5"
        ):
            return (
                self.turnover_timing_0_5
                if self.turnover_timing_0_5 is not None
                else self.turnover_timing
            )
        if (
            resolved == Strategies.TurnOverTiming_10
            or normalized_key == "turnover_timing_1_0"
        ):
            return (
                self.turnover_timing_1_0
                if self.turnover_timing_1_0 is not None
                else self.turnover_timing
            )
        if resolved == Strategies.TurnOverTiming or normalized_key.startswith(
            "turnover_timing"
        ):
            return self.turnover_timing
        return None

    def get_budget(self, strategy_key: str) -> Decimal:
        """Returns the budget for a strategy. Decimal('0') if not budget-based."""
        normalized_key = strategy_key.replace(".", "_").lower()
        turnover_config = self._resolve_turnover_config(strategy_key, normalized_key)
        if turnover_config is not None:
            return turnover_config.budget

        canonical = STRATEGY_ALIASES.get(normalized_key)
        target_name = canonical.value if canonical is not None else normalized_key
        config = getattr(self, str(target_name), None)
        return config.budget if config else _ZERO_DECIMAL

    def get_risk_amount(self, strategy_key: str) -> Decimal:
        """Returns the risk amount for a strategy. Decimal('0') if not risk-based."""
        normalized_key = strategy_key.replace(".", "_").lower()

        canonical = STRATEGY_ALIASES.get(normalized_key)
        target_name = canonical.value if canonical is not None else normalized_key
        config = getattr(self, str(target_name), None)
        return config.risk_amount if config else _ZERO_DECIMAL

    def get_max_slots(self, strategy_key: str, default: int = 1) -> int:
        """Returns configured max_slots for a strategy, falling back to default."""
        normalized_key = strategy_key.replace(".", "_").lower()
        turnover_config = self._resolve_turnover_config(strategy_key, normalized_key)
        if turnover_config is not None:
            return (
                turnover_config.max_slots
                if turnover_config.max_slots is not None
                else default
            )

        canonical = STRATEGY_ALIASES.get(normalized_key)
        target_name = canonical.value if canonical is not None else normalized_key
        config = getattr(self, str(target_name), None)
        if config is not None and config.max_slots is not None:
            return int(config.max_slots)
        return default


class SymbolOverride(TypedDict, total=False):
    """Optional contract definition overrides for a specific symbol in order generation."""

    target_symbol: str
    sec_type: str
    exchange: str
    currency: str


# ---------------------------------------------------------
# Part 2: Main Application Configuration
# ---------------------------------------------------------


def _parse_database_config(db_data: dict[str, Any]) -> DatabaseConfig:
    """Parses database configuration with default merge logic."""
    if not db_data:
        return DatabaseConfig()

    loaded_files = db_data.get("files", {})
    merged_files = DEFAULT_DB_FILES.copy()
    merged_files.update(loaded_files)
    db_data["files"] = merged_files

    loaded_folders = db_data.get("folders", {})
    merged_folders = DEFAULT_DB_FOLDERS.copy()
    merged_folders.update(loaded_folders)
    db_data["folders"] = merged_folders

    return DatabaseConfig(**db_data)


def _extract_strategy_config_from_dict(data: dict[str, Any]) -> PortfolioStrategyConfig:
    """Extracts budget, risk, max_slots, and optional filter flags from a strategy mapping."""
    raw_budget = data.get("budget", data.get("quantity", _ZERO_DECIMAL))
    raw_risk = data.get("risk_amount", _ZERO_DECIMAL)
    raw_market_filter = data.get("market_filter_enabled", True)
    raw_regime_mode = data.get("regime_mode", "combined")
    raw_max_slots = data.get("max_slots")
    budget = _to_config_decimal(raw_budget)
    risk = _to_config_decimal(raw_risk)
    return PortfolioStrategyConfig(
        budget=budget,
        risk_amount=risk,
        market_filter_enabled=bool(raw_market_filter),
        regime_mode=_normalize_regime_mode(raw_regime_mode),
        max_slots=_normalize_max_slots(raw_max_slots),
    )


def _parse_strategy_config_entry(strat_val: Any) -> PortfolioStrategyConfig:
    """Parses a strategy configuration dictionary or list of properties."""
    if isinstance(strat_val, dict):
        return _extract_strategy_config_from_dict(strat_val)

    if isinstance(strat_val, list):
        merged: dict[str, Any] = {}
        for prop in strat_val:
            if isinstance(prop, dict):
                merged.update(prop)
        return _extract_strategy_config_from_dict(merged)

    return PortfolioStrategyConfig()


def _extract_strategy_configs(
    strategies_data: Any,
) -> dict[str, PortfolioStrategyConfig]:
    """Parses raw strategy dictionary or list entries into typed strategy configs."""
    strat_configs: dict[str, PortfolioStrategyConfig] = {}
    if isinstance(strategies_data, dict):
        for strat_name, strat_val in strategies_data.items():
            if isinstance(strat_val, dict | list):
                strat_configs[strat_name] = _parse_strategy_config_entry(strat_val)
    elif isinstance(strategies_data, list):
        for entry in strategies_data:
            if isinstance(entry, dict):
                for strat_name, strat_val in entry.items():
                    strat_configs[strat_name] = _parse_strategy_config_entry(strat_val)
    return strat_configs


def _parse_portfolio_config(portfolio_data: dict[str, Any]) -> PortfolioConfig:
    """Parses portfolio strategy budgets from raw dictionary."""
    if not portfolio_data or "strategies" not in portfolio_data:
        logger.warning(
            "No 'portfolio.strategies' section in settings.yaml; "
            "using default sizing for all strategies."
        )
        return PortfolioConfig()

    strat_configs = _extract_strategy_configs(portfolio_data["strategies"])
    consumed_keys: set[str] = set()

    def get_strat_config(
        name: str,
        default_budget: Decimal = _ZERO_DECIMAL,
        default_risk: Decimal = _ZERO_DECIMAL,
    ) -> PortfolioStrategyConfig:
        if name in strat_configs:
            consumed_keys.add(name)
            return strat_configs[name]
        if default_budget > _ZERO_DECIMAL:
            logger.warning(
                "Portfolio sizing for '%s' not found in settings.yaml; "
                "using default budget=%s USD.",
                name,
                default_budget,
            )
        return PortfolioStrategyConfig(budget=default_budget, risk_amount=default_risk)

    def get_optional_strat_config(*names: str) -> PortfolioStrategyConfig | None:
        for name in names:
            if name in strat_configs:
                consumed_keys.add(name)
                return strat_configs[name]
        return None

    portfolio_config = PortfolioConfig(
        dip_buyer=get_strat_config("dip_buyer", default_budget=Decimal("2500")),
        turnover_timing=get_strat_config(
            "turnover_timing", default_budget=Decimal("2500")
        ),
        turnover_timing_0_5=get_optional_strat_config(
            str(Strategies.TurnOverTiming_05), "turnover_timing_0_5"
        ),
        turnover_timing_1_0=get_optional_strat_config(
            str(Strategies.TurnOverTiming_10), "turnover_timing_1_0"
        ),
        two_percent=get_strat_config("two_percent", default_budget=Decimal("2000")),
        ndx_momentum=get_strat_config("ndx_momentum", default_budget=Decimal("10000")),
        tgim=get_strat_config("tgim", default_budget=Decimal("10000")),
        bridge_scout=get_strat_config("bridge_scout", default_budget=Decimal("10000")),
        bounce_bandit=get_strat_config(
            "bounce_bandit", default_budget=Decimal("10000")
        ),
        croc_setup=get_strat_config("croc_setup", default_risk=Decimal("100")),
        hold_target=get_strat_config("hold_target", default_risk=Decimal("100")),
        split_target=get_strat_config("split_target", default_risk=Decimal("100")),
        wounded_bull_sprint=get_strat_config(
            "wounded_bull_sprint", default_budget=Decimal("10000")
        ),
        ikarus_fade=get_strat_config("ikarus_fade", default_budget=Decimal("10000")),
        anchor_rui=get_strat_config("anchor_rui", default_budget=Decimal("6666.67")),
    )

    for unknown_key in sorted(set(strat_configs) - consumed_keys):
        logger.warning(
            "Unknown portfolio strategy key '%s' in settings.yaml (ignored).",
            unknown_key,
        )

    return portfolio_config


def _parse_order_overrides(
    order_overrides_data: Any,
) -> dict[str, SymbolOverride]:
    """Parses symbol override definitions."""
    order_overrides: dict[str, SymbolOverride] = {}
    if not isinstance(order_overrides_data, dict):
        return order_overrides

    for symbol, override in order_overrides_data.items():
        if isinstance(override, dict):
            override_typed: SymbolOverride = {}
            if "target_symbol" in override:
                override_typed["target_symbol"] = str(override["target_symbol"])
            if "sec_type" in override:
                override_typed["sec_type"] = str(override["sec_type"])
            if "exchange" in override:
                override_typed["exchange"] = str(override["exchange"])
            if "currency" in override:
                override_typed["currency"] = str(override["currency"])
            order_overrides[str(symbol)] = override_typed

    return order_overrides


@dataclass
class AppConfig:
    """Top-level application configuration combining all subsections."""

    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    webserver: WebserverConfig = field(default_factory=WebserverConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    worker: WebhookWorkerConfig = field(default_factory=WebhookWorkerConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    telegram: TelegramConfig = field(default_factory=TelegramConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    order_overrides: dict[str, SymbolOverride] = field(default_factory=dict)
    mcp: MCPConfig = field(default_factory=MCPConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        """Recursively converts a dictionary (from YAML) into nested dataclasses.

        Performs smart-merging to fill in missing keys from older config files.
        """
        db_config = _parse_database_config(data.get("database", {}))

        web_data = data.get("webserver", {})
        web_config = WebserverConfig(**web_data) if web_data else WebserverConfig()

        logging_data = data.get("logging", {})
        logging_config = (
            LoggingConfig(**logging_data) if logging_data else LoggingConfig()
        )

        worker_data = data.get("webhook_worker", {})
        worker_config = (
            WebhookWorkerConfig(**worker_data) if worker_data else WebhookWorkerConfig()
        )

        security_data = data.get("security", {})
        if security_data and "whitelist" in security_data:
            security_data["whitelist"] = tuple(security_data["whitelist"])
        security_config = (
            SecurityConfig(**security_data) if security_data else SecurityConfig()
        )

        telegram_data = data.get("telegram", {})
        telegram_config = (
            TelegramConfig(**telegram_data) if telegram_data else TelegramConfig()
        )

        portfolio_config = _parse_portfolio_config(data.get("portfolio", {}))
        order_overrides = _parse_order_overrides(data.get("order_overrides", {}))

        mcp_data = data.get("mcp", {})
        mcp_config = (
            MCPConfig(enabled=bool(mcp_data.get("enabled", False)))
            if isinstance(mcp_data, dict)
            else MCPConfig()
        )

        return cls(
            database=db_config,
            webserver=web_config,
            logging=logging_config,
            worker=worker_config,
            security=security_config,
            telegram=telegram_config,
            portfolio=portfolio_config,
            order_overrides=order_overrides,
            mcp=mcp_config,
        )


# ---------------------------------------------------------
# Part 3: Environment Config (Secrets)
# ---------------------------------------------------------


@dataclass(frozen=True)
class EnvConfig:
    APP_ENV: str
    SECRET_KEY: str


# ---------------------------------------------------------
# Part 4: Configuration Manager
# ---------------------------------------------------------


class ConfigManager:
    def __init__(self) -> None:
        # Expose the base directory for path resolution
        self.BASE_DIR = BASE_DIR

        self.env = self._load_env()
        self.app = self._load_or_create_yaml()

        self._apply_env_overrides()

        # Computed absolute path for databases (base_folder defaults to 'data')
        self.db_root_path = BASE_DIR / self.app.database.base_folder
        self.db_root_path.mkdir(parents=True, exist_ok=True)

        # Computed absolute path for log files
        self.logging_root_path = BASE_DIR / self.app.logging.base_folder
        self.logging_root_path.mkdir(parents=True, exist_ok=True)

    def _load_env(self) -> EnvConfig:
        app_env = os.getenv("APP_ENV", "development")
        secret_key = os.getenv("FLASK_SECRET_KEY")
        if not secret_key:
            if app_env == "production":
                raise RuntimeError(
                    "❌ SECURITY: FLASK_SECRET_KEY is not set in a production environment!"
                )
            secret_key = secrets.token_hex(32)

        return EnvConfig(
            APP_ENV=app_env,
            SECRET_KEY=secret_key,
        )

    def _apply_env_overrides(self) -> None:
        """Applies environment variable overrides to the loaded config.

        Creates a new frozen TelegramConfig with overridden values rather
        than mutating the existing instance.
        """
        telegram_token = os.getenv("TELEGRAM_TOKEN", self.app.telegram.token)
        telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID", self.app.telegram.chat_id)
        env_enabled = os.getenv("TELEGRAM_ENABLED")
        telegram_enabled = (
            env_enabled.lower() == "true" if env_enabled else self.app.telegram.enabled
        )

        # Replace the frozen TelegramConfig with a new instance
        overridden_telegram = TelegramConfig(
            token=telegram_token,
            chat_id=telegram_chat_id,
            enabled=telegram_enabled,
        )
        # AppConfig is not frozen, so we can reassign its telegram attribute
        self.app.telegram = overridden_telegram

    def _load_or_create_yaml(self) -> AppConfig:
        if not CONFIG_FILE.exists():
            logger.info("Creating default config: %s", CONFIG_FILE)
            default_config = AppConfig()

            def dataclass_to_dict(obj: object) -> object:
                if hasattr(obj, "__dataclass_fields__"):
                    return {
                        k: dataclass_to_dict(v)
                        for k, v in getattr(obj, "__dict__", {}).items()
                        if v is not None
                    }
                if isinstance(obj, list | tuple):
                    return [dataclass_to_dict(v) for v in obj]
                if isinstance(obj, dict):
                    return {k: dataclass_to_dict(v) for k, v in obj.items()}
                if isinstance(obj, Decimal):
                    return str(obj)
                return obj

            try:
                with open(CONFIG_FILE, "w") as config_file:
                    yaml.safe_dump(
                        dataclass_to_dict(default_config), config_file, sort_keys=False
                    )
            except Exception as error:
                logger.error("Could not write config: %s", error)

            return default_config

        try:
            with open(CONFIG_FILE) as config_file:
                data = yaml.safe_load(config_file) or {}
                return AppConfig.from_dict(data)
        except Exception as error:
            logger.error("Failed to load config: %s", error)
            sys.exit(1)

    def _is_within_allowed_roots(self, target_path: Path) -> bool:
        """Verifies that target_path resides within the data directory or workspace root."""
        return target_path.is_relative_to(
            self.db_root_path.resolve()
        ) or target_path.is_relative_to(BASE_DIR.resolve())

    def get_path(self, key: str) -> Path:
        """Retrieves a configured file path with path-traversal protection."""
        if key == "ranking_yaml":
            warnings.warn(
                "Config key 'ranking_yaml' (ranking_2026.yaml) is deprecated and "
                "scheduled for future removal.",
                DeprecationWarning,
                stacklevel=2,
            )
        filename = self.app.database.files.get(key)
        if not filename:
            raise KeyError(f"Missing configured path key: {key}")

        target_path = (self.db_root_path / filename).resolve()

        # Security: Prevent Path Traversal (allow base data folder or workspace root)
        if not self._is_within_allowed_roots(target_path):
            logger.error("❌ SECURITY: Path Traversal Attempt blocked: %s", filename)
            raise ValueError(f"Insecure path detected: {filename}")

        return target_path

    def get_folder(self, key: str) -> Path:
        """Retrieves a configured folder path with path-traversal protection."""
        foldername = self.app.database.folders.get(key, key)
        target_path = (self.db_root_path / foldername).resolve()

        # Security: Prevent Path Traversal (allow base data folder or workspace root)
        if not self._is_within_allowed_roots(target_path):
            logger.error(
                "❌ SECURITY: Path Traversal Attempt blocked in folder: %s",
                foldername,
            )
            raise ValueError(f"Insecure folder path detected: {foldername}")

        target_path.mkdir(parents=True, exist_ok=True)
        return target_path

    # Helper methods
    def get_db_path(self, db_key: str) -> str:
        return str(self.get_path(db_key))

    def get_log_path(self) -> str:
        filename = self.app.logging.file_name
        return str(self.logging_root_path / filename)

    def get_strategy_path(self) -> Path:
        return self.get_path("strategy_yaml")


# Singleton
settings = ConfigManager()
