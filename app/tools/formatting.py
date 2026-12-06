"""Formatting utilities for localization, dates, and signal context parsing."""

import json
import math
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any


def format_german_number(
    value: float | int | Decimal | str | None,
    decimals: int = 2,
    prefix_plus: bool = False,
    default: str = "-",
) -> str:
    """Formats a numeric value using German locale conventions (e.g. 1.234,56).

    Dot is used as the thousands separator and comma as the decimal separator.
    Commercial rounding (ROUND_HALF_UP) is used to avoid IEEE 754 floating point artifacts.

    Args:
        value: Numeric value (float, int, Decimal, or numeric str), or None.
        decimals: Number of decimal places (default: 2).
        prefix_plus: If True, prepends '+' for strictly positive numbers.
        default: Fallback string when value is None or not a valid number.

    Returns:
        Formatted string in German format (e.g. '1.xxx,xx').
    """
    if value is None or value == "":
        return default

    try:
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return default
        decimal_value = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return str(value)

    if decimal_value.is_nan() or decimal_value.is_infinite():
        return default

    quantize_exponent = Decimal("10") ** -decimals if decimals > 0 else Decimal("1")
    rounded_decimal = decimal_value.quantize(quantize_exponent, rounding=ROUND_HALF_UP)

    # Normalize values that round to 0 to avoid '-0,0'
    if rounded_decimal == 0:
        rounded_decimal = Decimal("0")

    formatted = f"{abs(rounded_decimal):,.{decimals}f}"
    german_formatted = formatted.translate(str.maketrans(",.", ".,"))

    prefix = ""
    if rounded_decimal < 0:
        prefix = "-"
    elif prefix_plus and rounded_decimal > 0:
        prefix = "+"

    return f"{prefix}{german_formatted}"


def format_iso_date(value: object, default: str = "") -> str:
    """Extracts the YYYY-MM-DD date prefix from an ISO timestamp or date-like value.

    Args:
        value: Date, datetime, pandas Timestamp, ISO string, or None.
        default: Fallback string returned when value is None or blank.

    Returns:
        Normalized date prefix (e.g. '2026-07-07') or default.
    """
    if value is None:
        return default
    raw_text = str(value).strip()
    if not raw_text:
        return default
    return raw_text.split("T", maxsplit=1)[0].split(" ", maxsplit=1)[0]


def parse_signal_context(
    raw_context: object,
    *,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Parses a trade or screener signal_context payload into a plain dictionary.

    Args:
        raw_context: Raw dict, JSON string, or None stored in ``signal_context``.
        raise_on_error: When True, raises ValueError on malformed JSON or
            non-object JSON payloads so shell callers can log contextual warnings.

    Returns:
        Parsed dictionary copy, or empty dict when empty/invalid (non-strict).
    """
    if raw_context is None:
        return {}
    if isinstance(raw_context, dict):
        return dict(raw_context)

    error_message: str | None = None
    parsed: object = None

    if not isinstance(raw_context, str):
        error_message = f"Unsupported signal_context type: {type(raw_context).__name__}"
    elif stripped := raw_context.strip():
        try:
            parsed = json.loads(stripped)
        except (json.JSONDecodeError, TypeError) as parse_error:
            if raise_on_error:
                raise ValueError(
                    f"Invalid signal_context JSON: {parse_error}"
                ) from parse_error
            return {}
        if isinstance(parsed, dict):
            return parsed
        error_message = (
            f"Expected JSON object in signal_context, got {type(parsed).__name__}"
        )

    if error_message and raise_on_error:
        raise ValueError(error_message)
    return {}
