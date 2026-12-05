"""TradingView WebSocket historical bar client (vendored from tvdatafeed 2.1.0, MIT)."""

import datetime
import enum
import json
import logging
import re
import secrets
import string
from typing import Any

import pandas as pd
import requests
from websocket import WebSocket, create_connection

logger = logging.getLogger(__name__)

_SESSION_LENGTH = 12
_HTTP_TIMEOUT_SECONDS = 10
_WS_TIMEOUT_SECONDS = 5
_MIN_BAR_FIELDS = 10


class Interval(enum.Enum):
    """Supported TradingView chart bar intervals."""

    in_30_minute = "30"
    in_daily = "1D"


class TvDatafeed:
    """Minimal synchronous TradingView historical OHLCV client over WebSocket."""

    _sign_in_url = "https://www.tradingview.com/accounts/signin/"
    _ws_url = "wss://data.tradingview.com/socket.io/websocket"
    _ws_headers = json.dumps({"Origin": "https://data.tradingview.com"})
    _signin_headers = {"Referer": "https://www.tradingview.com"}

    def __init__(
        self,
        username: str | None = None,
        password: str | None = None,
    ) -> None:
        """Create a TvDatafeed client (anonymous mode when credentials are omitted)."""
        token = self._authenticate(username, password)
        if token is None:
            # TradingView public anonymous sentinel token
            token = "unauthorized_user_token"  # nosec B105
            logger.warning(
                "you are using nologin method, data you access may be limited"
            )
        self.token: str = token
        self.ws: WebSocket | None = None
        self.session: str = self._generate_session("qs_")
        self.chart_session: str = self._generate_session("cs_")

    def _authenticate(
        self,
        username: str | None,
        password: str | None,
    ) -> str | None:
        """Authenticate against TradingView when credentials are provided."""
        if username is None or password is None:
            return None

        payload = {"username": username, "password": password, "remember": "on"}
        try:
            response = requests.post(
                url=self._sign_in_url,
                data=payload,
                headers=self._signin_headers,
                timeout=_HTTP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            token = response.json()["user"]["auth_token"]
            return str(token) if token else None
        except (requests.RequestException, KeyError, TypeError, ValueError):
            logger.error("error while signin")
            return None

    def _create_connection(self) -> WebSocket:
        """Open a fresh TradingView WebSocket connection."""
        logger.debug("creating websocket connection")
        websocket_client = create_connection(
            self._ws_url,
            headers=self._ws_headers,
            timeout=_WS_TIMEOUT_SECONDS,
        )
        self.ws = websocket_client
        return websocket_client

    @staticmethod
    def _generate_session(prefix: str) -> str:
        """Generate a random TradingView session identifier."""
        random_suffix = "".join(
            secrets.choice(string.ascii_lowercase) for _ in range(_SESSION_LENGTH)
        )
        return f"{prefix}{random_suffix}"

    @staticmethod
    def _create_message(func: str, param_list: list[Any]) -> str:
        """Frame a TradingView Socket.IO control message."""
        body = json.dumps({"m": func, "p": param_list}, separators=(",", ":"))
        return f"~m~{len(body)}~m~{body}"

    def _send_message(
        self,
        websocket_client: WebSocket,
        func: str,
        args: list[Any],
    ) -> None:
        """Send a framed message over the active WebSocket connection."""
        websocket_client.send(self._create_message(func, args))

    @staticmethod
    def _parse_bar_row(raw_entry: str, *, has_volume: bool) -> tuple[list[Any], bool]:
        """Parse a single serialized bar entry into [datetime, O, H, L, C, V]."""
        parts = re.split(r"\[|:|,|\]", raw_entry)
        timestamp = datetime.datetime.fromtimestamp(float(parts[4]))
        row: list[Any] = [timestamp]
        volume_present = has_volume

        for field_index in range(5, _MIN_BAR_FIELDS):
            if not volume_present and field_index == _MIN_BAR_FIELDS - 1:
                row.append(0.0)
                continue
            try:
                row.append(float(parts[field_index]))
            except (ValueError, IndexError):
                volume_present = False
                row.append(0.0)
                logger.debug("no volume data")

        return row, volume_present

    @classmethod
    def _create_dataframe(cls, raw_data: str, symbol: str) -> pd.DataFrame | None:
        """Parse raw TradingView WebSocket payload into an OHLCV DataFrame."""
        match = re.search(r'"s":\[(.+?)\}\]', raw_data)
        if match is None:
            logger.error("no data, please check the exchange and symbol")
            return None

        entries = match.group(1).split(',{"')
        rows: list[list[Any]] = []
        has_volume = True

        for entry in entries:
            row, has_volume = cls._parse_bar_row(entry, has_volume=has_volume)
            rows.append(row)

        dataframe = pd.DataFrame(
            rows,
            columns=["datetime", "open", "high", "low", "close", "volume"],
        ).set_index("datetime")
        dataframe.insert(0, "symbol", value=symbol)
        return dataframe

    @staticmethod
    def _format_symbol(
        symbol: str,
        exchange: str,
        contract: int | None = None,
    ) -> str:
        """Format symbol as EXCHANGE:SYMBOL (with optional continuous futures suffix)."""
        if ":" in symbol:
            return symbol
        if contract is None:
            return f"{exchange}:{symbol}"
        if isinstance(contract, int):
            return f"{exchange}:{symbol}{contract}!"
        raise ValueError("not a valid contract")

    def _subscribe_series(
        self,
        websocket_client: WebSocket,
        formatted_symbol: str,
        interval_value: str,
        number_of_bars: int,
        *,
        extended_session: bool,
    ) -> None:
        """Send TradingView session setup and historical series subscription frames."""
        session_mode = '"extended"' if extended_session else '"regular"'
        symbol_payload = (
            f'={{"symbol":"{formatted_symbol}",'
            f'"adjustment":"splits","session":{session_mode}}}'
        )
        self._send_message(websocket_client, "set_auth_token", [self.token])
        self._send_message(
            websocket_client, "chart_create_session", [self.chart_session, ""]
        )
        self._send_message(websocket_client, "quote_create_session", [self.session])
        self._send_message(
            websocket_client,
            "quote_set_fields",
            [
                self.session,
                "ch",
                "chp",
                "current_session",
                "description",
                "local_description",
                "language",
                "exchange",
                "fractional",
                "is_tradable",
                "lp",
                "lp_time",
                "minmov",
                "minmove2",
                "original_name",
                "pricescale",
                "pro_name",
                "short_name",
                "type",
                "update_mode",
                "volume",
                "currency_code",
                "rchp",
                "rtc",
            ],
        )
        self._send_message(
            websocket_client,
            "quote_add_symbols",
            [self.session, formatted_symbol, {"flags": ["force_permission"]}],
        )
        self._send_message(
            websocket_client, "quote_fast_symbols", [self.session, formatted_symbol]
        )
        self._send_message(
            websocket_client,
            "resolve_symbol",
            [self.chart_session, "symbol_1", symbol_payload],
        )
        self._send_message(
            websocket_client,
            "create_series",
            [
                self.chart_session,
                "s1",
                "s1",
                "symbol_1",
                interval_value,
                number_of_bars,
            ],
        )
        self._send_message(
            websocket_client, "switch_timezone", [self.chart_session, "exchange"]
        )

    def get_hist(  # noqa: PLR0913, PLR0917 - preserves upstream TvDatafeed.get_hist contract
        self,
        symbol: str,
        exchange: str = "NSE",
        interval: Interval = Interval.in_daily,
        n_bars: int = 10,
        fut_contract: int | None = None,
        extended_session: bool = False,
    ) -> pd.DataFrame | None:
        """Fetch historical OHLCV bars from TradingView."""
        formatted_symbol = self._format_symbol(
            symbol=symbol,
            exchange=exchange,
            contract=fut_contract,
        )
        websocket_client = self._create_connection()
        raw_chunks: list[str] = []

        try:
            self._subscribe_series(
                websocket_client,
                formatted_symbol,
                interval.value,
                n_bars,
                extended_session=extended_session,
            )
            logger.debug("getting data for %s...", formatted_symbol)
            while True:
                try:
                    result = websocket_client.recv()
                except Exception as exc:
                    logger.error(exc)
                    break
                text_chunk = (
                    result.decode("utf-8", errors="replace")
                    if isinstance(result, bytes)
                    else str(result)
                )
                raw_chunks.append(text_chunk)
                if "series_completed" in text_chunk:
                    break
        finally:
            try:
                websocket_client.close()
            except Exception as exc:
                logger.debug("Error closing TradingView websocket: %s", exc)
            self.ws = None

        return self._create_dataframe("\n".join(raw_chunks), formatted_symbol)
