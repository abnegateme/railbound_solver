"""Mutable draft primitives used by the whiteboard level editor."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from railbound.geometry import CellCoord
from railbound.level import Port


class PrimitiveKind(StrEnum):
    """The basic tools currently available in the editor palette."""

    OBSTACLE = "obstacle"
    RAIL = "rail"
    GOAL = "goal"
    WAGON = "wagon"


@dataclass(frozen=True, slots=True)
class ObstacleTile:
    """A cell which cannot contain or accept rail."""


@dataclass(frozen=True, slots=True)
class RailTile:
    """An editable two- or three-port rail and its currently active pair."""

    ports: tuple[Port, ...] = (Port.WEST, Port.EAST)
    connection: tuple[Port, Port] = (Port.WEST, Port.EAST)

    def __post_init__(self) -> None:
        if len(self.ports) not in (2, 3):
            raise ValueError("an editable rail must have two or three ports")
        if len(set(self.ports)) != len(self.ports):
            raise ValueError("rail ports must be unique")
        if self.connection[0] == self.connection[1]:
            raise ValueError("a rail connection must use distinct ports")
        if any(port not in self.ports for port in self.connection):
            raise ValueError("the active connection must use rail ports")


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


type BoardItem = ObstacleTile | RailTile | GoalRailTile | WagonRailTile


@dataclass(slots=True)
class BoardDraft:
    """An editable board of primitives awaiting solver formalization."""

    rows: int = 8
    cols: int = 10
    items: dict[CellCoord, list[BoardItem]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._validate_dimensions(self.rows, self.cols)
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
