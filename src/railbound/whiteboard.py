"""Mutable draft primitives used by the whiteboard level editor."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from railbound.geometry import CellCoord
from railbound.level import (
    Actor,
    ArrivalRequirement,
    Button,
    ButtonActivation,
    Direction,
    Gate,
    Level,
    Port,
    RailInventory,
    RailPieceCount,
    Station,
    Switch,
    TerrainCell,
    TrackPiece,
    TrackTransition,
    TunnelEndpoint,
    WinCondition,
)


class PrimitiveKind(StrEnum):
    """The basic tools currently available in the editor palette."""

    OBSTACLE = "obstacle"
    STATION = "station"
    SWITCH = "channel_switch"
    EXCLUDED = "excluded"
    RAIL = "rail"
    BUTTON = "button"
    GATE = "gate"
    GOAL = "goal"
    WAGON = "wagon"
    TUNNEL = "tunnel"


@dataclass(frozen=True, slots=True)
class ObstacleTile:
    """A cell which cannot contain or accept rail."""


@dataclass(frozen=True, slots=True)
class StationTile:
    """A blocked passenger station assigned to one numbered wagon."""

    direction: Port = Port.EAST
    number: int = 1

    def __post_init__(self) -> None:
        if self.number < 1:
            raise ValueError("a station wagon number must be positive")


@dataclass(frozen=True, slots=True)
class ExcludedTile:
    """A visually empty cell explicitly excluded from placement search."""


@dataclass(frozen=True, slots=True)
class RailTile:
    """An editable two-, three-, or four-port rail and its primary pair."""

    ports: tuple[Port, ...] = (Port.WEST, Port.EAST)
    connection: tuple[Port, Port] = (Port.WEST, Port.EAST)

    def __post_init__(self) -> None:
        if len(self.ports) not in (2, 3, 4):
            raise ValueError("an editable rail must have two, three, or four ports")
        if len(set(self.ports)) != len(self.ports):
            raise ValueError("rail ports must be unique")
        if self.connection[0] == self.connection[1]:
            raise ValueError("a rail connection must use distinct ports")
        if any(port not in self.ports for port in self.connection):
            raise ValueError("the active connection must use rail ports")


def _validate_device_rail(ports: tuple[Port, Port], channel: str) -> None:
    if len(ports) != 2 or ports[0] == ports[1]:
        raise ValueError("a device rail must have two distinct ports")
    if len(channel) != 1 or not "A" <= channel <= "Z":
        raise ValueError("a device channel must have one letter from A to Z")


@dataclass(frozen=True, slots=True)
class ButtonRailTile:
    """A two- or three-port rail that toggles devices when entered."""

    ports: tuple[Port, ...] = (Port.WEST, Port.EAST)
    connection: tuple[Port, Port] = (Port.WEST, Port.EAST)
    channel: str = "A"

    def __post_init__(self) -> None:
        if len(self.ports) not in (2, 3):
            raise ValueError("a button rail must have two or three ports")
        RailTile(ports=self.ports, connection=self.connection)
        if len(self.channel) != 1 or not "A" <= self.channel <= "Z":
            raise ValueError("a device channel must have one letter from A to Z")


@dataclass(frozen=True, slots=True)
class SwitchRailTile:
    """A three-port rail toggled by buttons on its channel."""

    ports: tuple[Port, Port, Port] = (Port.NORTH, Port.EAST, Port.WEST)
    connection: tuple[Port, Port] = (Port.NORTH, Port.EAST)
    channel: str = "A"

    def __post_init__(self) -> None:
        RailTile(ports=self.ports, connection=self.connection)
        if len(self.ports) != 3 or _switch_branch(self.ports) not in self.connection:
            raise ValueError("a channel switch must connect its branch to one output")
        if len(self.channel) != 1 or not "A" <= self.channel <= "Z":
            raise ValueError("a device channel must have one letter from A to Z")


@dataclass(frozen=True, slots=True)
class GateRailTile:
    """A two-port rail blocked while its gate is closed."""

    ports: tuple[Port, Port] = (Port.WEST, Port.EAST)
    channel: str = "A"
    initial_state: Literal["open", "closed"] = "closed"

    def __post_init__(self) -> None:
        _validate_device_rail(self.ports, self.channel)
        if self.initial_state not in ("open", "closed"):
            raise ValueError("a gate must initially be open or closed")


@dataclass(frozen=True, slots=True)
class GoalRailTile:
    """A terminal rail entered through one side of the cell."""

    port: Port = Port.WEST


@dataclass(frozen=True, slots=True)
class WagonRailTile:
    """A numbered wagon standing on a straight rail and facing one side."""

    direction: Port = Port.EAST
    number: int = 1

    def __post_init__(self) -> None:
        if self.number < 1:
            raise ValueError("a wagon number must be positive")


@dataclass(frozen=True, slots=True)
class TunnelTile:
    """One occupied tunnel mouth, paired by a single uppercase letter."""

    pair_id: str = "A"
    port: Port = Port.WEST

    def __post_init__(self) -> None:
        if len(self.pair_id) != 1 or not "A" <= self.pair_id <= "Z":
            raise ValueError("a tunnel pair must have one letter from A to Z")


type BoardItem = (
    ExcludedTile
    | ObstacleTile
    | StationTile
    | RailTile
    | ButtonRailTile
    | SwitchRailTile
    | GateRailTile
    | GoalRailTile
    | WagonRailTile
    | TunnelTile
)


@dataclass(slots=True)
class BoardDraft:
    """An editable board of primitives awaiting solver formalization."""

    rows: int = 8
    cols: int = 10
    items: dict[CellCoord, list[BoardItem]] = field(default_factory=dict)
    rail_budget: int = 3

    def __post_init__(self) -> None:
        self._validate_dimensions(self.rows, self.cols)
        if self.rail_budget < 0:
            raise ValueError("rail budget must be non-negative")
        if any(not self.contains(cell) for cell in self.items):
            raise ValueError("board items must be inside the grid")

    @property
    def occupied_cells(self) -> frozenset[CellCoord]:
        """Return cells containing at least one semantic item."""
        return frozenset(cell for cell, items in self.items.items() if items)

    @property
    def minimum_rows(self) -> int:
        """Return the smallest row count that retains all placed items."""
        return max((cell.row + 1 for cell in self.occupied_cells), default=1)

    @property
    def minimum_cols(self) -> int:
        """Return the smallest column count that retains all placed items."""
        return max((cell.col + 1 for cell in self.occupied_cells), default=1)

    def contains(self, cell: CellCoord) -> bool:
        """Return whether a coordinate lies inside the current grid."""
        return 0 <= cell.row < self.rows and 0 <= cell.col < self.cols

    def item_at(self, cell: CellCoord) -> BoardItem | None:
        """Return the top item in a cell, if one has been placed."""
        items = self.items.get(cell)
        return items[-1] if items else None

    def place(self, cell: CellCoord, item: BoardItem) -> None:
        """Place one primitive, replacing the previous contents of the cell."""
        if not self.contains(cell):
            raise ValueError("board items must be inside the grid")
        self.items[cell] = [item]

    def remove(self, cell: CellCoord) -> None:
        """Remove every item from a cell."""
        self.items.pop(cell, None)

    def resize(self, rows: int, cols: int) -> None:
        """Resize without discarding items beyond the new lower or right edge."""
        self._validate_dimensions(rows, cols)
        if rows < self.minimum_rows or cols < self.minimum_cols:
            raise ValueError("the grid cannot be smaller than its last occupied row or column")
        self.rows = rows
        self.cols = cols

    @staticmethod
    def _validate_dimensions(rows: int, cols: int) -> None:
        if rows < 1 or cols < 1:
            raise ValueError("board dimensions must be positive")


_PORT_ORDER = (Port.NORTH, Port.EAST, Port.SOUTH, Port.WEST)
_OPPOSITE_PORT = {
    Port.NORTH: Port.SOUTH,
    Port.EAST: Port.WEST,
    Port.SOUTH: Port.NORTH,
    Port.WEST: Port.EAST,
}


def rotate_board_item(item: BoardItem, quarter_turns: int) -> BoardItem:
    """Rotate a directional primitive clockwise in quarter turns."""
    turns = quarter_turns % len(_PORT_ORDER)
    if turns == 0:
        return item

    def rotate_port(port: Port) -> Port:
        return _PORT_ORDER[(_PORT_ORDER.index(port) + turns) % len(_PORT_ORDER)]

    if isinstance(item, RailTile):
        ports = frozenset(rotate_port(port) for port in item.ports)
        return RailTile(
            ports=tuple(port for port in _PORT_ORDER if port in ports),
            connection=(rotate_port(item.connection[0]), rotate_port(item.connection[1])),
        )
    if isinstance(item, ButtonRailTile):
        ports = frozenset(rotate_port(port) for port in item.ports)
        return ButtonRailTile(
            ports=tuple(port for port in _PORT_ORDER if port in ports),
            connection=(rotate_port(item.connection[0]), rotate_port(item.connection[1])),
            channel=item.channel,
        )
    if isinstance(item, SwitchRailTile):
        return SwitchRailTile(
            ports=(
                rotate_port(item.ports[0]),
                rotate_port(item.ports[1]),
                rotate_port(item.ports[2]),
            ),
            connection=(rotate_port(item.connection[0]), rotate_port(item.connection[1])),
            channel=item.channel,
        )
    if isinstance(item, StationTile):
        return StationTile(direction=rotate_port(item.direction), number=item.number)
    if isinstance(item, GateRailTile):
        return GateRailTile(
            ports=(rotate_port(item.ports[0]), rotate_port(item.ports[1])),
            channel=item.channel,
            initial_state=item.initial_state,
        )
    if isinstance(item, GoalRailTile):
        return GoalRailTile(port=rotate_port(item.port))
    if isinstance(item, WagonRailTile):
        return WagonRailTile(direction=rotate_port(item.direction), number=item.number)
    if isinstance(item, TunnelTile):
        return TunnelTile(pair_id=item.pair_id, port=rotate_port(item.port))
    return item


def formalize_board(board: BoardDraft, *, level_id: str = "whiteboard") -> Level:
    """Compile an editable whiteboard drawing into a validated solver level."""
    ordered_items = sorted(board.items.items(), key=lambda entry: (entry[0].row, entry[0].col))
    wagons = [
        (cell, item)
        for cell, items in ordered_items
        if items and isinstance(item := items[-1], WagonRailTile)
    ]
    goals = [
        (cell, item)
        for cell, items in ordered_items
        if items and isinstance(item := items[-1], GoalRailTile)
    ]
    if not wagons:
        raise ValueError("place at least one wagon before solving")
    if len(goals) != 1:
        raise ValueError("the current ruleset requires exactly one goal rail")
    numbers = [wagon.number for _, wagon in wagons]
    if len(set(numbers)) != len(numbers):
        raise ValueError("wagon numbers must be unique")
    station_numbers = {
        item.number
        for _, items in ordered_items
        if items and isinstance(item := items[-1], StationTile)
    }
    missing_numbers = sorted(station_numbers - set(numbers))
    if missing_numbers:
        raise ValueError(f"station {missing_numbers[0]} requires a matching wagon")
    tunnels = [
        (cell, item)
        for cell, items in ordered_items
        if items and isinstance(item := items[-1], TunnelTile)
    ]
    tunnel_counts = Counter(item.pair_id for _, item in tunnels)
    invalid_pairs = sorted(label for label, count in tunnel_counts.items() if count != 2)
    if invalid_pairs:
        raise ValueError(f"tunnel {invalid_pairs[0]} must have exactly two exits")

    fixed_tracks: list[TrackPiece] = []
    switches: list[Switch] = []
    buttons: list[Button] = []
    gates: list[Gate] = []
    stations: list[Station] = []
    terrain: list[TerrainCell] = []
    occupied = set(board.occupied_cells)
    for cell, items in ordered_items:
        if not items:
            continue
        item = items[-1]
        cell_id = f"r{cell.row}-c{cell.col}"
        if isinstance(item, ObstacleTile):
            terrain.append(TerrainCell(cell=cell, kind="obstacle"))
        elif isinstance(item, StationTile):
            terrain.append(TerrainCell(cell=cell, kind="station"))
            stations.append(
                Station(
                    id=f"station-{cell_id}",
                    cell=cell,
                    direction=item.direction,
                    number=item.number,
                )
            )
        elif isinstance(item, ExcludedTile):
            terrain.append(TerrainCell(cell=cell, kind="solver-excluded"))
        elif isinstance(item, (RailTile, ButtonRailTile, SwitchRailTile)):
            if len(item.ports) == 3:
                branch = _switch_branch(item.ports)
                outputs = tuple(
                    port for port in _PORT_ORDER if port in item.ports and port is not branch
                )
                selected = (
                    next(port for port in item.connection if port is not branch)
                    if branch in item.connection
                    else item.connection[1]
                )
                switches.append(
                    Switch(
                        id=f"switch-{cell_id}",
                        cell=cell,
                        entry_port=branch,
                        output_ports=(outputs[0], outputs[1]),
                        initial_output=selected,
                        channel=item.channel if isinstance(item, SwitchRailTile) else None,
                    )
                )
            else:
                transitions = [
                    TrackTransition(entry_port=item.connection[0], exit_port=item.connection[1])
                ]
                if len(item.ports) == 4:
                    remaining = tuple(port for port in _PORT_ORDER if port not in item.connection)
                    transitions.append(
                        TrackTransition(entry_port=remaining[0], exit_port=remaining[1])
                    )
                fixed_tracks.append(
                    TrackPiece(
                        id=f"track-{cell_id}",
                        cell=cell,
                        ports=item.ports,
                        transitions=tuple(transitions),
                    )
                )
            if isinstance(item, ButtonRailTile):
                buttons.append(
                    Button(
                        id=f"button-{cell_id}",
                        cell=cell,
                        channel=item.channel,
                        activation_behavior=ButtonActivation.TOGGLE,
                    )
                )
        elif isinstance(item, GateRailTile):
            fixed_tracks.append(
                TrackPiece(
                    id=f"device-track-{cell_id}",
                    cell=cell,
                    ports=item.ports,
                    transitions=(
                        TrackTransition(entry_port=item.ports[0], exit_port=item.ports[1]),
                    ),
                )
            )
            gates.append(
                Gate(
                    id=f"gate-{cell_id}",
                    cell=cell,
                    channel=item.channel,
                    initial_state=item.initial_state,
                )
            )
        elif isinstance(item, WagonRailTile):
            direction = Port(item.direction.value)
            fixed_tracks.append(
                TrackPiece(
                    id=f"wagon-track-{cell_id}",
                    cell=cell,
                    ports=(direction, _OPPOSITE_PORT[direction]),
                    transitions=(
                        TrackTransition(
                            entry_port=direction,
                            exit_port=_OPPOSITE_PORT[direction],
                        ),
                    ),
                )
            )
        elif isinstance(item, GoalRailTile):
            fixed_tracks.append(
                TrackPiece(
                    id=f"goal-track-{cell_id}",
                    cell=cell,
                    ports=(item.port,),
                    transitions=(),
                )
            )

    sorted_wagons = sorted(wagons, key=lambda entry: entry[1].number)
    actors = tuple(
        Actor(
            id=f"wagon-{wagon.number}",
            cell=cell,
            direction=Direction(wagon.direction.value),
            number=wagon.number,
        )
        for cell, wagon in sorted_wagons
    )
    goal_cell, goal = goals[0]
    actor_ids = tuple(actor.id for actor in actors)
    return Level(
        id=level_id,
        rows=board.rows,
        cols=board.cols,
        terrain=tuple(terrain),
        buildable_cells=tuple(
            CellCoord(row=row, col=col)
            for row in range(board.rows)
            for col in range(board.cols)
            if CellCoord(row=row, col=col) not in occupied
        ),
        fixed_tracks=tuple(fixed_tracks),
        actors=actors,
        switches=tuple(switches),
        buttons=tuple(buttons),
        gates=tuple(gates),
        stations=tuple(stations),
        tunnel_endpoints=tuple(
            TunnelEndpoint(
                id=f"tunnel-{item.pair_id}-r{cell.row}-c{cell.col}",
                cell=cell,
                pair_id=item.pair_id,
                entry_port=item.port,
                exit_port=item.port,
            )
            for cell, item in tunnels
        ),
        rail_inventory=RailInventory(
            total_budget=board.rail_budget,
            piece_counts=(
                RailPieceCount(piece_kind="straight", count=board.rail_budget),
                RailPieceCount(piece_kind="curve", count=board.rail_budget),
                RailPieceCount(piece_kind="switch", count=board.rail_budget),
            ),
        ),
        win_condition=WinCondition(
            required_arrivals=tuple(
                ArrivalRequirement(
                    actor_id=actor_id,
                    target_cell=goal_cell,
                    entry_port=goal.port,
                )
                for actor_id in actor_ids
            ),
            arrival_order=actor_ids,
        ),
    )


def _switch_branch(ports: tuple[Port, ...]) -> Port:
    """Return the non-collinear side of a valid three-port junction."""
    if len(ports) != 3:
        raise ValueError("a switch must have exactly three ports")
    return next(port for port in ports if _OPPOSITE_PORT[port] not in ports)
