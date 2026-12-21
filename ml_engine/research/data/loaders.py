"""Pure-Python ARFF loader for authentic research datasets."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass

PARSER_VERSION = "arff-purepy-v1.0"

_ATTRIBUTE_RE = re.compile(
    r"^@attribute\s+('[^']+'|\"[^\"]+\"|\S+)\s+(.+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ArffAttribute:
    """Single ARFF @attribute declaration."""

    name: str
    declared_type: str
    nominal_values: tuple[str, ...] | None = None


@dataclass(frozen=True)
class ArffDataset:
    """Parsed ARFF dataset preserving raw string tokens."""

    relation: str
    attributes: tuple[ArffAttribute, ...]
    rows: tuple[tuple[str, ...], ...]
    parser_version: str = PARSER_VERSION

    @property
    def attribute_names(self) -> tuple[str, ...]:
        return tuple(attr.name for attr in self.attributes)


def _unquote_name(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        return token[1:-1]
    return token


def _parse_attribute(line: str, line_no: int) -> ArffAttribute:
    match = _ATTRIBUTE_RE.match(line)
    if not match:
        raise ValueError(f"Malformed @attribute declaration on line {line_no}: {line}")
    name = _unquote_name(match.group(1).strip())
    raw_type = match.group(2).strip()
    if raw_type.startswith("{") and raw_type.endswith("}"):
        inner = raw_type[1:-1].strip()
        nominal_values = tuple(_unquote_name(v.strip()) for v in inner.split(",") if v.strip())
        if not nominal_values:
            raise ValueError(f"Empty nominal attribute domain on line {line_no}: {line}")
        return ArffAttribute(
            name=name,
            declared_type="nominal",
            nominal_values=nominal_values,
        )
    return ArffAttribute(name=name, declared_type=raw_type.lower(), nominal_values=None)


def parse_arff(raw_bytes: bytes, source_name: str = "<bytes>") -> ArffDataset:
    """Parse raw ARFF bytes into an immutable ArffDataset.

    Raises ValueError on encoding errors, missing headers, or malformed rows.
    """
    if not raw_bytes:
        raise ValueError(f"ARFF input '{source_name}' is empty")
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"ARFF input '{source_name}' is not valid UTF-8: {exc}") from exc

    relation: str | None = None
    attributes: list[ArffAttribute] = []
    rows: list[tuple[str, ...]] = []
    in_data = False

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("%"):
            continue

        if not in_data:
            lower = stripped.lower()
            if lower.startswith("@relation"):
                parts = stripped.split(None, 1)
                if len(parts) < 2 or not parts[1].strip():
                    raise ValueError(f"Missing @relation name on line {line_no}")
                relation = _unquote_name(parts[1].strip())
            elif lower.startswith("@attribute"):
                attributes.append(_parse_attribute(stripped, line_no))
            elif lower == "@data":
                if relation is None:
                    raise ValueError(f"@data encountered before @relation in '{source_name}'")
                if not attributes:
                    raise ValueError(f"@data encountered with zero @attribute declarations in '{source_name}'")
                in_data = True
            else:
                raise ValueError(
                    f"Unexpected header line {line_no} in '{source_name}': {stripped}"
                )
        else:
            parsed = next(csv.reader(io.StringIO(stripped), skipinitialspace=True))
            if len(parsed) != len(attributes):
                raise ValueError(
                    f"Row width mismatch on line {line_no} in '{source_name}': "
                    f"expected {len(attributes)} fields, got {len(parsed)}"
                )
            rows.append(tuple(cell.strip() for cell in parsed))

    if not in_data:
        raise ValueError(f"Missing @data section in ARFF input '{source_name}'")

    return ArffDataset(
        relation=relation or "",
        attributes=tuple(attributes),
        rows=tuple(rows),
        parser_version=PARSER_VERSION,
    )
