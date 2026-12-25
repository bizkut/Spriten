"""Input validation for project and generation payloads."""

from __future__ import annotations

import uuid
from typing import Any

from ..pipeline.palette import PaletteError, normalize_hex
from .errors import APIError

ART_STYLES = ("pixel_art", "cartoon", "anime", "hand_drawn", "chibi")
RESOLUTIONS = ("16x16", "32x32", "64x64", "128x128", "256x256", "512x512")
VIEW_ANGLES = ("side_scroll", "top_down", "isometric", "front_facing")
PIXEL_PERFECT_MODES = ("auto", "on", "off")
MAX_PALETTE_COLORS = 32


def invalid(field: str, reason: str) -> APIError:
    return APIError(
        "VALIDATION_FAILED",
        f"invalid `{field}`: {reason}",
        hint={"action": "fix", "details": {"field": field, "reason": reason}},
    )


def require_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise invalid("body", "must be a JSON object")
    return payload


def get_str(
    payload: dict[str, Any],
    key: str,
    *,
    required: bool = False,
    default: str | None = None,
    max_len: int | None = None,
    allow_empty: bool = False,
) -> str | None:
    if key not in payload or payload[key] is None:
        if required:
            raise invalid(key, "is required")
        return default
    value = payload[key]
    if not isinstance(value, str):
        raise invalid(key, "must be a string")
    value = value.strip()
    if not value and not allow_empty:
        raise invalid(key, "must not be empty")
    if max_len is not None and len(value) > max_len:
        raise invalid(key, f"must be at most {max_len} characters")
    return value


def get_bool(payload: dict[str, Any], key: str, *, default: bool = False) -> bool:
    if key not in payload or payload[key] is None:
        return default
    value = payload[key]
    if not isinstance(value, bool):
        raise invalid(key, "must be a boolean")
    return value


def get_int(
    payload: dict[str, Any],
    key: str,
    *,
    default: int | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
    required: bool = False,
) -> int | None:
    if key not in payload or payload[key] is None:
        if required:
            raise invalid(key, "is required")
        return default
    value = payload[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise invalid(key, "must be an integer")
    if minimum is not None and value < minimum:
        raise invalid(key, f"must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise invalid(key, f"must be <= {maximum}")
    return value


def get_choice(
    payload: dict[str, Any],
    key: str,
    choices: tuple[str, ...],
    *,
    default: str | None = None,
    required: bool = False,
) -> str | None:
    if key not in payload or payload[key] is None:
        if required:
            raise invalid(key, f"is required (one of: {', '.join(choices)})")
        return default
    value = payload[key]
    if not isinstance(value, str):
        raise invalid(key, "must be a string")
    if value not in choices:
        raise invalid(key, f"must be one of: {', '.join(choices)}")
    return value


def parse_resolution(value: str) -> tuple[int, int]:
    if not isinstance(value, str) or value not in RESOLUTIONS:
        raise invalid("resolution", f"must be one of: {', '.join(RESOLUTIONS)}")
    w, h = value.split("x")
    return int(w), int(h)


def parse_palette(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        raise invalid(
            "palette",
            "palette preset names are not supported yet; pass an array of #RRGGBB hex strings",
        )
    if not isinstance(value, list):
        raise invalid("palette", "must be an array of hex strings or a preset name")
    if not value:
        raise invalid("palette", "must contain at least one color")
    if len(value) > MAX_PALETTE_COLORS:
        raise invalid("palette", f"must contain at most {MAX_PALETTE_COLORS} colors")
    out: list[str] = []
    seen: set[str] = set()
    for i, item in enumerate(value):
        if not isinstance(item, str):
            raise invalid("palette", f"item {i} must be a #RRGGBB string")
        try:
            hex_color = normalize_hex(item)
        except PaletteError as exc:
            raise invalid("palette", f"item {i}: {exc}") from exc
        if hex_color not in seen:
            seen.add(hex_color)
            out.append(hex_color)
    return out


def parse_request_id(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise invalid("requestId", "must be a UUID string")
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError) as exc:
        raise invalid("requestId", "must be a UUID") from exc
    return str(parsed)
