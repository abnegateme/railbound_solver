"""Versioned persistence for editable whiteboard drawings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final, Literal, cast

from railbound.geometry import CellCoord
from railbound.level import Port
from railbound.whiteboard import (
    BoardDraft,
    ButtonRailTile,
    ExcludedTile,
    GateRailTile,
    GoalRailTile,
    ObstacleTile,
    PrimitiveKind,
    RailTile,
    StationTile,
    SwitchRailTile,
    TunnelTile,
    WagonRailTile,
)

WHITEBOARD_SCHEMA_VERSION: Final = 1
WHITEBOARD_RULESET_VERSION: Final = "railbound-whiteboard-v1"


def save_board_draft(board: BoardDraft, path: Path) -> None:
    """Save an editable drawing without converting it into a solver level."""
    items: list[dict[str, Any]] = []
    for cell in sorted(board.occupied_cells, key=lambda value: (value.row, value.col)):
        item = board.item_at(cell)
        if item is None:
            continue
        record: dict[str, Any] = {"cell": {"row": cell.row, "col": cell.col}}
        if isinstance(item, ObstacleTile):
            record["kind"] = PrimitiveKind.OBSTACLE.value
        elif isinstance(item, StationTile):
            record.update(
                kind=PrimitiveKind.STATION.value,
                direction=item.direction.value,
                number=item.number,
            )
        elif isinstance(item, ExcludedTile):
            record["kind"] = PrimitiveKind.EXCLUDED.value
        elif isinstance(item, RailTile):
            record.update(
                kind=PrimitiveKind.RAIL.value,
                ports=[port.value for port in item.ports],
                connection=[port.value for port in item.connection],
            )
        elif isinstance(item, ButtonRailTile):
            record.update(
                kind=PrimitiveKind.BUTTON.value,
                ports=[port.value for port in item.ports],
                connection=[port.value for port in item.connection],
                channel=item.channel,
            )
        elif isinstance(item, SwitchRailTile):
            record.update(
                kind=PrimitiveKind.SWITCH.value,
                ports=[port.value for port in item.ports],
                connection=[port.value for port in item.connection],
                channel=item.channel,
            )
        elif isinstance(item, GateRailTile):
            record.update(
                kind=PrimitiveKind.GATE.value,
                ports=[port.value for port in item.ports],
                channel=item.channel,
                initial_state=item.initial_state,
            )
        elif isinstance(item, GoalRailTile):
            record.update(kind=PrimitiveKind.GOAL.value, port=item.port.value)
        elif isinstance(item, WagonRailTile):
            record.update(
                kind=PrimitiveKind.WAGON.value,
                direction=item.direction.value,
                number=item.number,
            )
        elif isinstance(item, TunnelTile):
            record.update(
                kind=PrimitiveKind.TUNNEL.value, pair_id=item.pair_id, port=item.port.value
            )
        items.append(record)
    document = {
        "schema_version": WHITEBOARD_SCHEMA_VERSION,
        "ruleset_version": WHITEBOARD_RULESET_VERSION,
        "rows": board.rows,
        "cols": board.cols,
        "rail_budget": board.rail_budget,
        "items": items,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def load_board_draft(path: Path) -> BoardDraft:
    """Load and validate one editable whiteboard drawing."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    document = _mapping(raw, "whiteboard document")
    expected = {"schema_version", "ruleset_version", "rows", "cols", "rail_budget", "items"}
    unknown = sorted(set(document) - expected)
    if unknown:
        raise ValueError(f"unknown whiteboard fields: {', '.join(unknown)}")
    if document.get("schema_version") != WHITEBOARD_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported whiteboard schema version: {document.get('schema_version')!r}"
        )
    if document.get("ruleset_version") != WHITEBOARD_RULESET_VERSION:
        raise ValueError(f"unsupported whiteboard ruleset: {document.get('ruleset_version')!r}")
    rows = _integer(document.get("rows"), "rows")
    cols = _integer(document.get("cols"), "cols")
    rail_budget = _integer(document.get("rail_budget"), "rail_budget")
    raw_items = document.get("items")
    if not isinstance(raw_items, list):
        raise ValueError("whiteboard items must be an array")
    board = BoardDraft(rows=rows, cols=cols, rail_budget=rail_budget)
    for index, raw_item in enumerate(raw_items):
        item = _mapping(raw_item, f"items[{index}]")
        cell_data = _mapping(item.get("cell"), f"items[{index}].cell")
        cell = CellCoord(
            row=_integer(cell_data.get("row"), f"items[{index}].cell.row"),
            col=_integer(cell_data.get("col"), f"items[{index}].cell.col"),
        )
        if board.item_at(cell) is not None:
            raise ValueError(f"whiteboard contains duplicate cell ({cell.row}, {cell.col})")
        kind = item.get("kind")
        if kind == PrimitiveKind.OBSTACLE.value:
            _require_fields(item, {"cell", "kind"}, index)
            board.place(cell, ObstacleTile())
        elif kind == PrimitiveKind.STATION.value:
            expected = {"cell", "kind", "direction"}
            if "number" in item:
                expected.add("number")
            _require_fields(item, expected, index)
            board.place(
                cell,
                StationTile(
                    direction=_port(item.get("direction"), f"items[{index}].direction"),
                    number=_integer(item.get("number", 1), f"items[{index}].number"),
                ),
            )
        elif kind == PrimitiveKind.EXCLUDED.value:
            _require_fields(item, {"cell", "kind"}, index)
            board.place(cell, ExcludedTile())
        elif kind == PrimitiveKind.RAIL.value:
            _require_fields(item, {"cell", "kind", "ports", "connection"}, index)
            board.place(
                cell,
                RailTile(
                    ports=_ports(item.get("ports"), f"items[{index}].ports"),
                    connection=_connection(item.get("connection"), f"items[{index}].connection"),
                ),
            )
        elif kind == PrimitiveKind.BUTTON.value:
            expected = {"cell", "kind", "ports", "channel"}
            if "connection" in item:
                expected.add("connection")
            _require_fields(item, expected, index)
            ports = _ports(item.get("ports"), f"items[{index}].ports")
            connection = _connection(
                item.get("connection", item.get("ports")), f"items[{index}].connection"
            )
            board.place(
                cell,
                ButtonRailTile(
                    ports=ports,
                    connection=connection,
                    channel=_channel(item.get("channel"), f"items[{index}].channel"),
                ),
            )
        elif kind == PrimitiveKind.SWITCH.value:
            _require_fields(item, {"cell", "kind", "ports", "connection", "channel"}, index)
            ports = _ports(item.get("ports"), f"items[{index}].ports")
            if len(ports) != 3:
                raise ValueError(f"items[{index}].ports must contain three directions")
            board.place(
                cell,
                SwitchRailTile(
                    ports=(ports[0], ports[1], ports[2]),
                    connection=_connection(item.get("connection"), f"items[{index}].connection"),
                    channel=_channel(item.get("channel"), f"items[{index}].channel"),
                ),
            )
        elif kind == PrimitiveKind.GATE.value:
            _require_fields(item, {"cell", "kind", "ports", "channel", "initial_state"}, index)
            board.place(
                cell,
                GateRailTile(
                    ports=_connection(item.get("ports"), f"items[{index}].ports"),
                    channel=_channel(item.get("channel"), f"items[{index}].channel"),
                    initial_state=_gate_state(
                        item.get("initial_state"), f"items[{index}].initial_state"
                    ),
                ),
            )
        elif kind == PrimitiveKind.GOAL.value:
            _require_fields(item, {"cell", "kind", "port"}, index)
            board.place(cell, GoalRailTile(port=_port(item.get("port"), f"items[{index}].port")))
        elif kind == PrimitiveKind.WAGON.value:
            _require_fields(item, {"cell", "kind", "direction", "number"}, index)
            board.place(
                cell,
                WagonRailTile(
                    direction=_port(item.get("direction"), f"items[{index}].direction"),
                    number=_integer(item.get("number"), f"items[{index}].number"),
                ),
            )
        elif kind == PrimitiveKind.TUNNEL.value:
            _require_fields(item, {"cell", "kind", "pair_id", "port"}, index)
            pair_id = item.get("pair_id")
            if not isinstance(pair_id, str):
                raise ValueError(f"items[{index}].pair_id must be a letter from A to Z")
            board.place(
                cell,
                TunnelTile(pair_id=pair_id, port=_port(item.get("port"), f"items[{index}].port")),
            )
        else:
            raise ValueError(f"unknown primitive kind at items[{index}]: {kind!r}")
    return board


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be an object")
    return cast(dict[str, Any], value)


def _integer(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    return value


def _port(value: object, name: str) -> Port:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be one of N, E, S, or W")
    try:
        return Port(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be one of N, E, S, or W") from error


def _ports(value: object, name: str) -> tuple[Port, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return tuple(_port(port, f"{name}[]") for port in value)


def _connection(value: object, name: str) -> tuple[Port, Port]:
    ports = _ports(value, name)
    if len(ports) != 2:
        raise ValueError(f"{name} must contain exactly two ports")
    return ports[0], ports[1]


def _require_fields(item: dict[str, Any], expected: set[str], index: int) -> None:
    actual = set(item)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        details = [
            *(f"missing {field}" for field in missing),
            *(f"unknown {field}" for field in unknown),
        ]
        raise ValueError(f"invalid items[{index}]: {', '.join(details)}")


def _channel(value: object, name: str) -> str:
    if not isinstance(value, str) or len(value) != 1 or not "A" <= value <= "Z":
        raise ValueError(f"{name} must be a letter from A to Z")
    return value


def _gate_state(value: object, name: str) -> Literal["open", "closed"]:
    if value not in ("open", "closed"):
        raise ValueError(f"{name} must be open or closed")
    return cast(Literal["open", "closed"], value)
