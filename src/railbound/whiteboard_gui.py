"""Native sketch-style editor shell for composing Railbound levels."""

from __future__ import annotations

from itertools import combinations
from math import atan2, floor, hypot, pi, sin
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Literal, cast

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, QThread, Qt, Signal, Slot
from PySide6.QtGui import (
    QColor,
    QCloseEvent,
    QFont,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPolygonF,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from railbound.geometry import CellCoord
from railbound.level import Level, Port
from railbound.solver import (
    CandidateOutcome,
    SolverLimits,
    SolverOptions,
    SolverProgress,
    SolverResult,
    SolverSolution,
    SolverStatus,
    searchable_buildable_cells,
    solve,
)
from railbound.solver.pruning import PLANNING_STATES_PER_BATCH, minimum_required_rails
from railbound.topology import RailPlacement, rail_piece_transitions
from railbound.whiteboard import (
    BoardDraft,
    BoardItem,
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
    formalize_board,
    rotate_board_item,
)
from railbound.whiteboard_io import load_board_draft, save_board_draft

_MAX_GRID_SIZE = 64
_BOARD_INSET = 48.0
_CHALK = QColor("#d9e4d9")
_CHALK_MUTED = QColor("#91a79b")
_ACCENT = QColor("#efb84a")
_SOLUTION = QColor("#78c7f2")
_INTERACTIVE_MAX_TICKS = 10_000
_MIN_SEARCH_PREVIEW_INTERVAL_SECONDS = 1.0 / 60.0
_SEARCH_PREVIEW_PERIOD_FRACTION = 0.5
_ITERATION_PERIOD_SMOOTHING = 0.2
_PORT_ORDER = (Port.NORTH, Port.EAST, Port.SOUTH, Port.WEST)
_OPPOSITE_PORT = {
    Port.NORTH: Port.SOUTH,
    Port.EAST: Port.WEST,
    Port.SOUTH: Port.NORTH,
    Port.WEST: Port.EAST,
}
_PORT_LABELS = {
    Port.NORTH: "North ↑",
    Port.EAST: "East →",
    Port.SOUTH: "South ↓",
    Port.WEST: "West ←",
}
_WINDOW_STYLE = """
QMainWindow, QWidget#windowRoot {
    background: #111815;
    color: #edf2ed;
}
QFrame#header {
    background: #18231f;
    border-bottom: 1px solid #2c3b35;
}
QLabel#brand {
    color: #f5f2e8;
    font-size: 20px;
    font-weight: 700;
}
QLabel#subtitle, QLabel#fieldLabel, QLabel#boardMeta, QLabel#panelNote {
    color: #91a79b;
}
QLabel#fieldLabel {
    font-size: 11px;
    font-weight: 600;
}
QLabel#gridBadge {
    padding: 7px 12px;
    color: #dce8df;
    background: #23332d;
    border: 1px solid #34483f;
    border-radius: 14px;
    font-weight: 600;
}
QSpinBox {
    min-width: 72px;
    min-height: 34px;
    padding: 0 8px;
    color: #edf2ed;
    background: #101814;
    border: 1px solid #3b5148;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 600;
    selection-background-color: #bf8b2d;
}
QSpinBox:hover {
    border-color: #718a7d;
}
QSpinBox:focus {
    border: 2px solid #efb84a;
}
QCheckBox {
    color: #dce8df;
    spacing: 7px;
}
QPushButton#calculateButton {
    min-height: 38px;
    padding: 0 22px;
    color: #172019;
    background: #efb84a;
    border: none;
    border-radius: 9px;
    font-weight: 700;
}
QPushButton#calculateButton:hover {
    background: #f4c665;
}
QPushButton#calculateButton:disabled {
    color: #708078;
    background: #2a3933;
}
QFrame#sidePanel {
    background: #17231f;
    border: 1px solid #31473e;
    border-radius: 12px;
}
QLabel#panelTitle {
    color: #f5f2e8;
    font-size: 13px;
    font-weight: 700;
}
QLabel#panelNote {
    font-size: 11px;
}
QPushButton#toolButton, QPushButton#portButton {
    min-height: 38px;
    padding: 0 10px;
    color: #dce8df;
    background: #1e3029;
    border: 1px solid #3a5147;
    border-radius: 8px;
    text-align: left;
}
QPushButton#toolButton:hover, QPushButton#portButton:hover {
    border-color: #718a7d;
    background: #253a32;
}
QPushButton#toolButton:checked, QPushButton#portButton:checked {
    color: #1b241e;
    background: #efb84a;
    border-color: #f4c665;
    font-weight: 700;
}
QPushButton#portButton {
    min-width: 52px;
    min-height: 32px;
    padding: 0 6px;
    text-align: center;
}
QComboBox {
    min-height: 34px;
    padding: 0 8px;
    color: #edf2ed;
    background: #101814;
    border: 1px solid #3b5148;
    border-radius: 8px;
}
QComboBox:hover, QComboBox:focus {
    border-color: #efb84a;
}
QComboBox QAbstractItemView {
    color: #edf2ed;
    background: #18251f;
    selection-background-color: #bf8b2d;
}
QFrame#canvasFrame {
    background: #1d352d;
    border: 1px solid #344b42;
    border-radius: 14px;
}
QLabel#hint {
    padding: 7px 12px;
    color: #aabbb0;
    background: rgba(14, 28, 23, 178);
    border: 1px solid #40584d;
    border-radius: 10px;
}
QStatusBar {
    color: #91a79b;
    background: #111815;
    border-top: 1px solid #23332d;
}
"""


class _SolverThread(QThread):
    """Own constructive search and its pause, resume, and stop signals."""

    progress = Signal(object)
    solution_found = Signal(object)
    planning_limit_reached = Signal(int)
    result_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, level: Level, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._level = level
        self._stop_requested = Event()
        self._resume_requested = Event()
        self._auto_continue = Event()
        self._pause_requested = Event()
        self._waiting_for_more = Event()
        self._completed_batches = 0

    def request_stop(self) -> None:
        """Request cooperative termination and retain discoveries."""
        self._stop_requested.set()
        self._resume_requested.set()

    def request_pause(self) -> None:
        """Pause at the next route-state batch boundary."""
        self._pause_requested.set()

    def pause_requested(self) -> bool:
        """Return whether a manual pause has been requested."""
        return self._pause_requested.is_set()

    def is_waiting_for_more(self) -> bool:
        """Return whether the planner is blocked for user input."""
        return self._waiting_for_more.is_set() and not self._resume_requested.is_set()

    def set_auto_continue(self, enabled: bool) -> None:
        """Set automatic continuation and release a non-manual pause."""
        if enabled:
            self._auto_continue.set()
            if self._waiting_for_more.is_set() and not self._pause_requested.is_set():
                self._resume_requested.set()
        else:
            self._auto_continue.clear()

    def continue_search(self) -> None:
        """Resume the paused planner, keeping the auto-continue preference."""
        self._pause_requested.clear()
        self._resume_requested.set()

    def run(self) -> None:
        """Execute the search in this thread and publish immutable results."""
        last_preview_at = float("-inf")
        last_iteration_at: float | None = None
        average_iteration_period = 0.0

        def observe(progress: SolverProgress) -> None:
            nonlocal average_iteration_period, last_iteration_at, last_preview_at
            now = monotonic()
            if last_iteration_at is not None:
                measured_period = now - last_iteration_at
                if average_iteration_period == 0.0:
                    average_iteration_period = measured_period
                else:
                    average_iteration_period += _ITERATION_PERIOD_SMOOTHING * (
                        measured_period - average_iteration_period
                    )
            last_iteration_at = now
            preview_interval = max(
                _MIN_SEARCH_PREVIEW_INTERVAL_SECONDS,
                average_iteration_period * _SEARCH_PREVIEW_PERIOD_FRACTION,
            )
            if (
                progress.outcome is not CandidateOutcome.SUCCEEDED
                and now - last_preview_at < preview_interval
            ):
                return
            self.progress.emit(progress)
            last_preview_at = now

        def wait_for_more() -> bool:
            if self._stop_requested.is_set():
                return False
            self._completed_batches += 1
            if self._auto_continue.is_set() and not self._pause_requested.is_set():
                return True
            self._resume_requested.clear()
            self._waiting_for_more.set()
            if self._auto_continue.is_set() and not self._pause_requested.is_set():
                self._waiting_for_more.clear()
                return True
            if self._stop_requested.is_set():
                self._waiting_for_more.clear()
                return False
            self.planning_limit_reached.emit(self._completed_batches)
            self._resume_requested.wait()
            self._waiting_for_more.clear()
            return not self._stop_requested.is_set()

        def publish_solution(solution: SolverSolution) -> None:
            self.solution_found.emit(solution)

        try:
            result = solve(
                self._level,
                SolverLimits(max_ticks=_INTERACTIVE_MAX_TICKS),
                options=SolverOptions(retain_unoptimized_solution=True),
                progress_observer=observe,
                solution_observer=publish_solution,
                stop_requested=self._stop_requested.is_set,
                continue_planning=wait_for_more,
            )
            self.result_ready.emit(result)
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")


class SketchBoard(QWidget):
    """Responsive chalkboard canvas with deterministic hand-drawn grid lines."""

    hovered_cell_changed = Signal(object)
    cell_clicked = Signal(object)
    cell_erase_requested = Signal(object)
    item_rotated = Signal(object, object)

    def __init__(self, board: BoardDraft, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._board = board
        self._hovered_cell: CellCoord | None = None
        self._selected_cell: CellCoord | None = None
        self._placement: RailPlacement | None = None
        self._locked = False
        self._grid_rect = QRectF()
        self._rotation_origin: tuple[CellCoord, BoardItem, QPointF, float] | None = None
        self._rotation_steps = 0
        self.setMouseTracking(True)
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        return QSize(900, 660)

    def board_resized(self) -> None:
        """Refresh the geometry after the draft dimensions change."""
        self._hovered_cell = None
        self._rotation_origin = None
        self.hovered_cell_changed.emit(None)
        self.update()

    def set_board(self, board: BoardDraft) -> None:
        """Replace the editable drawing after a load operation."""
        self._board = board
        self._selected_cell = None
        self._placement = None
        self.board_resized()

    def set_solution(self, placement: RailPlacement | None) -> None:
        """Overlay one solver placement on the existing drawing."""
        self._placement = placement
        self.update()

    def set_locked(self, locked: bool) -> None:
        """Block drawing gestures while search results are being viewed."""
        self._locked = locked
        if locked:
            self._rotation_origin = None
        if self._hovered_cell is not None:
            self._hovered_cell = None
            self.hovered_cell_changed.emit(None)
        self.update()

    def select_cell(self, cell: CellCoord | None) -> None:
        """Highlight the cell currently exposed by the inspector."""
        self._selected_cell = cell
        self.update()

    def board_changed(self) -> None:
        """Refresh primitive artwork after the draft changes."""
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_board(painter)
        self._grid_rect = self._fitted_grid_rect()
        if self._grid_rect.isEmpty():
            return
        self._paint_hover(painter)
        self._paint_grid(painter)
        self._paint_items(painter)
        self._paint_solution(painter)
        self._paint_selection(painter)
        self._paint_labels(painter)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._locked:
            return
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._rotate_drag(event.position())
        cell = self._cell_at(event.position())
        if cell == self._hovered_cell:
            return
        self._hovered_cell = cell
        self.hovered_cell_changed.emit(cell)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._locked:
            return
        self._rotation_origin = None
        cell = self._cell_at(event.position())
        if cell is None:
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.cell_erase_requested.emit(cell)
        elif event.button() == Qt.MouseButton.LeftButton:
            self.cell_clicked.emit(cell)
            item = self._board.item_at(cell)
            if isinstance(
                item,
                (
                    RailTile,
                    ButtonRailTile,
                    SwitchRailTile,
                    GateRailTile,
                    GoalRailTile,
                    WagonRailTile,
                    StationTile,
                    TunnelTile,
                ),
            ):
                self._rotation_origin = (
                    cell,
                    item,
                    event.position(),
                    self._rotation_start_angle(cell, item, event.position()),
                )
                self._rotation_steps = 0

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._rotation_origin = None

    def _rotation_start_angle(self, cell: CellCoord, item: BoardItem, point: QPointF) -> float:
        area = self._cell_rect(cell)
        center = area.center()
        dx, dy = point.x() - center.x(), point.y() - center.y()
        if hypot(dx, dy) >= min(area.width(), area.height()) * 0.12:
            return atan2(dy, dx)
        if isinstance(item, (RailTile, ButtonRailTile, SwitchRailTile)):
            port = item.connection[0]
        elif isinstance(item, GateRailTile):
            port = item.ports[0]
        elif isinstance(item, (WagonRailTile, StationTile)):
            port = item.direction
        elif isinstance(item, (GoalRailTile, TunnelTile)):
            port = item.port
        else:
            return 0.0
        return {
            Port.EAST: 0.0,
            Port.SOUTH: pi / 2,
            Port.WEST: pi,
            Port.NORTH: -pi / 2,
        }[port]

    def _rotate_drag(self, point: QPointF) -> None:
        if self._rotation_origin is None:
            return
        cell, item, pressed_at, start_angle = self._rotation_origin
        if (point - pressed_at).manhattanLength() < QApplication.startDragDistance():
            return
        area = self._cell_rect(cell)
        center = area.center()
        dx, dy = point.x() - center.x(), point.y() - center.y()
        if hypot(dx, dy) < min(area.width(), area.height()) * 0.12:
            return
        angle = atan2(dy, dx)
        delta = (angle - start_angle + pi) % (2 * pi) - pi
        steps = floor((delta + pi / 4) / (pi / 2)) % 4
        if steps == self._rotation_steps:
            return
        self._rotation_steps = steps
        self.item_rotated.emit(cell, rotate_board_item(item, steps))

    def leaveEvent(self, event: QEvent) -> None:
        del event
        if self._hovered_cell is not None:
            self._hovered_cell = None
            self.hovered_cell_changed.emit(None)
            self.update()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._grid_rect = self._fitted_grid_rect()

    def _paint_board(self, painter: QPainter) -> None:
        gradient = QLinearGradient(0.0, 0.0, float(width := self.width()), float(self.height()))
        gradient.setColorAt(0.0, QColor("#23483b"))
        gradient.setColorAt(0.52, QColor("#1c3c32"))
        gradient.setColorAt(1.0, QColor("#173128"))
        painter.fillRect(self.rect(), gradient)

        painter.setPen(QPen(QColor(225, 237, 226, 9), 1.0))
        height = self.height()
        for index in range(max(40, width // 13)):
            x = (index * 97 + 31) % max(width, 1)
            y = (index * 53 + 17) % max(height, 1)
            length = 5 + index % 19
            painter.drawLine(x, y, min(width, x + length), y + (index % 3) - 1)

    def _paint_grid(self, painter: QPainter) -> None:
        rect = self._grid_rect
        cell_width = rect.width() / self._board.cols
        cell_height = rect.height() / self._board.rows
        for col in range(self._board.cols + 1):
            x = rect.left() + col * cell_width
            self._draw_sketch_line(
                painter,
                QPointF(x, rect.top()),
                QPointF(x, rect.bottom()),
                seed=col * 19 + 7,
                boundary=col in (0, self._board.cols),
            )
        for row in range(self._board.rows + 1):
            y = rect.top() + row * cell_height
            self._draw_sketch_line(
                painter,
                QPointF(rect.left(), y),
                QPointF(rect.right(), y),
                seed=row * 23 + 101,
                boundary=row in (0, self._board.rows),
            )

    def _draw_sketch_line(
        self,
        painter: QPainter,
        start: QPointF,
        end: QPointF,
        *,
        seed: int,
        boundary: bool,
    ) -> None:
        color = QColor(_CHALK)
        color.setAlpha(180 if boundary else 92)
        painter.setPen(QPen(color, 1.65 if boundary else 1.05, Qt.PenStyle.SolidLine))
        painter.drawPath(self._wobbled_path(start, end, seed, 0.85))

        ghost = QColor(_CHALK)
        ghost.setAlpha(45 if boundary else 24)
        painter.setPen(QPen(ghost, 0.8))
        painter.drawPath(self._wobbled_path(start, end, seed + 43, 1.7))

    @staticmethod
    def _wobbled_path(start: QPointF, end: QPointF, seed: int, amplitude: float) -> QPainterPath:
        path = QPainterPath(start)
        horizontal = abs(end.x() - start.x()) >= abs(end.y() - start.y())
        for step in range(1, 13):
            progress = step / 12
            x = start.x() + (end.x() - start.x()) * progress
            y = start.y() + (end.y() - start.y()) * progress
            offset = sin(seed * 0.73 + step * 1.81) * amplitude
            if horizontal:
                y += offset
            else:
                x += offset
            path.lineTo(x, y)
        return path

    def _paint_hover(self, painter: QPainter) -> None:
        if self._locked or self._hovered_cell is None:
            return
        cell_width = self._grid_rect.width() / self._board.cols
        cell_height = self._grid_rect.height() / self._board.rows
        highlight = QRectF(
            self._grid_rect.left() + self._hovered_cell.col * cell_width + 2.0,
            self._grid_rect.top() + self._hovered_cell.row * cell_height + 2.0,
            max(0.0, cell_width - 4.0),
            max(0.0, cell_height - 4.0),
        )
        color = QColor(_ACCENT)
        color.setAlpha(35)
        painter.fillRect(highlight, color)

    def _paint_items(self, painter: QPainter) -> None:
        for cell, items in self._board.items.items():
            if not items:
                continue
            area = self._cell_rect(cell).adjusted(5.0, 5.0, -5.0, -5.0)
            item = items[-1]
            if isinstance(item, ObstacleTile):
                self._paint_obstacle(painter, area)
            elif isinstance(item, StationTile):
                self._paint_station(painter, area, item)
            elif isinstance(item, ExcludedTile):
                self._paint_excluded(painter, area)
            elif isinstance(item, RailTile):
                self._paint_rail(painter, area, item)
            elif isinstance(item, (ButtonRailTile, GateRailTile, SwitchRailTile)):
                self._paint_device(painter, area, item)
            elif isinstance(item, GoalRailTile):
                self._paint_goal(painter, area, item)
            elif isinstance(item, WagonRailTile):
                self._paint_wagon(painter, area, item)
            elif isinstance(item, TunnelTile):
                self._paint_tunnel(painter, area, item)

    def _paint_solution(self, painter: QPainter) -> None:
        if self._placement is None:
            return
        for rail in self._placement.rails:
            area = self._cell_rect(rail.cell).adjusted(5.0, 5.0, -5.0, -5.0)
            ports = {
                port
                for transition in rail_piece_transitions(
                    rail.piece_kind, rail.orientation, rail.switch_output
                )
                for port in (transition.entry_port, transition.exit_port)
            }
            active = ports
            if rail.switch_output is not None:
                active = {rail.orientation, rail.switch_output}
            for port in ports:
                color = QColor(_SOLUTION)
                if port not in active:
                    color.setAlpha(115)
                self._draw_rail_arm(painter, area, port, color)
            painter.setBrush(QColor("#1b332a"))
            painter.setPen(QPen(_SOLUTION, 2.5))
            painter.drawEllipse(area.center(), 4.5, 4.5)

    def _paint_obstacle(self, painter: QPainter, area: QRectF) -> None:
        painter.save()
        painter.setBrush(QColor("#31423b"))
        painter.setPen(QPen(QColor("#c9d5cc"), 2.0))
        rock = QPolygonF(
            [
                QPointF(area.left() + area.width() * 0.13, area.bottom() - area.height() * 0.18),
                QPointF(area.left() + area.width() * 0.24, area.top() + area.height() * 0.33),
                QPointF(area.left() + area.width() * 0.48, area.top() + area.height() * 0.14),
                QPointF(area.left() + area.width() * 0.78, area.top() + area.height() * 0.27),
                QPointF(area.right() - area.width() * 0.09, area.bottom() - area.height() * 0.2),
            ]
        )
        painter.drawPolygon(rock)
        painter.setPen(QPen(QColor(210, 225, 215, 85), 1.1))
        painter.drawLine(
            QPointF(area.left() + area.width() * 0.31, area.bottom() - area.height() * 0.18),
            QPointF(area.left() + area.width() * 0.5, area.top() + area.height() * 0.24),
        )
        painter.drawLine(
            QPointF(area.left() + area.width() * 0.58, area.bottom() - area.height() * 0.18),
            QPointF(area.left() + area.width() * 0.74, area.top() + area.height() * 0.35),
        )
        painter.restore()

    def _paint_station(self, painter: QPainter, area: QRectF, station: StationTile) -> None:
        painter.save()
        painter.setBrush(QColor("#31423b"))
        painter.setPen(QPen(QColor("#78c7f2"), 2.0))
        painter.drawRoundedRect(area.adjusted(3.0, 3.0, -3.0, -3.0), 6.0, 6.0)
        center = area.center()
        painter.setPen(QColor("#d9e4d9"))
        font = QFont(painter.font())
        font.setBold(True)
        font.setPointSize(max(8, int(min(area.width(), area.height()) * 0.22)))
        painter.setFont(font)
        painter.drawText(area, Qt.AlignmentFlag.AlignCenter, str(station.number))
        end = self._port_point(area, station.direction)
        delta = end - center
        tip = center + delta * 0.84
        base = center + delta * 0.48
        cross = QPointF(-delta.y(), delta.x()) * 0.18
        painter.setBrush(QColor("#78c7f2"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(QPolygonF([tip, base + cross, base - cross]))
        painter.restore()

    def _paint_excluded(self, painter: QPainter, area: QRectF) -> None:
        painter.save()
        color = QColor(_CHALK_MUTED)
        color.setAlpha(145)
        painter.setBrush(QColor(20, 34, 29, 105))
        painter.setPen(QPen(color, 1.8, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(area.adjusted(3.0, 3.0, -3.0, -3.0), 5.0, 5.0)
        painter.drawLine(area.topLeft() + QPointF(8.0, 8.0), area.bottomRight() - QPointF(8.0, 8.0))
        painter.drawLine(
            area.topRight() + QPointF(-8.0, 8.0), area.bottomLeft() + QPointF(8.0, -8.0)
        )
        painter.restore()

    def _paint_rail(self, painter: QPainter, area: QRectF, rail: RailTile) -> None:
        painter.save()
        active = frozenset(rail.connection)
        for port in rail.ports:
            color = QColor(_CHALK if len(rail.ports) == 2 or port in active else _CHALK_MUTED)
            color.setAlpha(230 if port in active else 125)
            self._draw_rail_arm(painter, area, port, color)
        center = area.center()
        painter.setBrush(QColor("#1b332a"))
        painter.setPen(QPen(_ACCENT if len(rail.ports) >= 3 else _CHALK, 2.0))
        painter.drawEllipse(center, 4.0, 4.0)
        painter.restore()

    def _paint_device(
        self, painter: QPainter, area: QRectF, item: ButtonRailTile | GateRailTile | SwitchRailTile
    ) -> None:
        painter.save()
        active_ports = (
            frozenset(item.connection)
            if isinstance(item, (ButtonRailTile, SwitchRailTile))
            else frozenset(item.ports)
        )
        for port in item.ports:
            color = QColor(_CHALK if port in active_ports else _CHALK_MUTED)
            self._draw_rail_arm(painter, area, port, color)
        center = area.center()
        if isinstance(item, ButtonRailTile):
            color = QColor(_ACCENT)
        elif isinstance(item, SwitchRailTile):
            color = QColor("#78c7f2")
        else:
            color = QColor("#e27870" if item.initial_state == "closed" else "#78c7f2")
        radius = min(area.width(), area.height()) * 0.23
        painter.setBrush(QColor("#1b332a"))
        painter.setPen(QPen(color, 2.4))
        painter.drawEllipse(center, radius, radius)
        font = QFont(painter.font())
        font.setBold(True)
        font.setPointSize(max(7, min(12, int(radius * 0.8))))
        painter.setFont(font)
        painter.setPen(color)
        painter.drawText(area, Qt.AlignmentFlag.AlignCenter, item.channel)
        if isinstance(item, GateRailTile) and item.initial_state == "closed":
            painter.setPen(QPen(color, 3.0))
            painter.drawLine(
                QPointF(center.x() - radius * 0.65, center.y() + radius * 0.7),
                QPointF(center.x() + radius * 0.65, center.y() + radius * 0.7),
            )
        painter.restore()

    def _paint_goal(self, painter: QPainter, area: QRectF, goal: GoalRailTile) -> None:
        painter.save()
        self._draw_rail_arm(painter, area, goal.port, _CHALK)
        center = area.center()
        radius = min(area.width(), area.height()) * 0.24
        painter.setBrush(QColor("#1b332a"))
        painter.setPen(QPen(_ACCENT, 2.4))
        painter.drawEllipse(center, radius, radius)
        painter.drawEllipse(center, radius * 0.46, radius * 0.46)
        painter.setBrush(_ACCENT)
        painter.drawEllipse(center, 2.5, 2.5)
        painter.restore()

    def _paint_tunnel(self, painter: QPainter, area: QRectF, tunnel: TunnelTile) -> None:
        painter.save()
        self._draw_rail_arm(painter, area, tunnel.port, _CHALK)
        center = area.center()
        radius = min(area.width(), area.height()) * 0.28
        painter.setBrush(QColor("#1b332a"))
        painter.setPen(QPen(_ACCENT, 2.4))
        painter.drawEllipse(center, radius, radius)
        font = QFont(painter.font())
        font.setBold(True)
        font.setPointSize(max(8, min(15, int(radius * 0.8))))
        painter.setFont(font)
        painter.setPen(_ACCENT)
        painter.drawText(area, Qt.AlignmentFlag.AlignCenter, tunnel.pair_id)
        painter.restore()

    def _paint_wagon(self, painter: QPainter, area: QRectF, wagon: WagonRailTile) -> None:
        painter.save()
        center = area.center()
        angle = {
            Port.EAST: 0.0,
            Port.SOUTH: 90.0,
            Port.WEST: 180.0,
            Port.NORTH: -90.0,
        }[wagon.direction]
        painter.translate(center)
        painter.rotate(angle)
        width = area.width()
        height = area.height()
        rail_color = QColor(_CHALK_MUTED)
        painter.setPen(QPen(rail_color, 1.5))
        painter.drawLine(
            QPointF(-width * 0.5, -height * 0.13), QPointF(width * 0.5, -height * 0.13)
        )
        painter.drawLine(QPointF(-width * 0.5, height * 0.13), QPointF(width * 0.5, height * 0.13))
        for step in range(-4, 5):
            x = width * step / 9
            painter.drawLine(QPointF(x, -height * 0.2), QPointF(x, height * 0.2))
        body = QRectF(-width * 0.3, -height * 0.28, width * 0.53, height * 0.56)
        painter.setBrush(QColor("#d9a642"))
        painter.setPen(QPen(QColor("#f8dda0"), 2.0))
        painter.drawRoundedRect(body, 5.0, 5.0)
        nose = QPolygonF(
            [
                QPointF(width * 0.23, -height * 0.28),
                QPointF(width * 0.38, 0.0),
                QPointF(width * 0.23, height * 0.28),
            ]
        )
        painter.drawPolygon(nose)
        painter.setBrush(QColor("#18231f"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(-width * 0.16, -height * 0.31), 3.0, 3.0)
        painter.drawEllipse(QPointF(width * 0.12, -height * 0.31), 3.0, 3.0)
        painter.drawEllipse(QPointF(-width * 0.16, height * 0.31), 3.0, 3.0)
        painter.drawEllipse(QPointF(width * 0.12, height * 0.31), 3.0, 3.0)
        painter.rotate(-angle)
        painter.setPen(QColor("#18231f"))
        font = QFont(painter.font())
        font.setBold(True)
        font.setPointSize(max(7, min(12, int(min(width, height) * 0.19))))
        painter.setFont(font)
        label_area = QRectF(-width * 0.22, -height * 0.2, width * 0.42, height * 0.4)
        painter.drawText(label_area, Qt.AlignmentFlag.AlignCenter, str(wagon.number))
        painter.restore()

    def _draw_rail_arm(self, painter: QPainter, area: QRectF, port: Port, color: QColor) -> None:
        center = area.center()
        end = self._port_point(area, port)
        dx = end.x() - center.x()
        dy = end.y() - center.y()
        length = max(abs(dx), abs(dy))
        if length == 0.0:
            return
        normal_x = -dy / length
        normal_y = dx / length
        spacing = min(area.width(), area.height()) * 0.07
        painter.setPen(QPen(color, 1.65))
        for side in (-1.0, 1.0):
            offset = QPointF(normal_x * spacing * side, normal_y * spacing * side)
            painter.drawLine(center + offset, end + offset)
        sleeper_color = QColor(color)
        sleeper_color.setAlpha(max(70, color.alpha() - 45))
        painter.setPen(QPen(sleeper_color, 1.0))
        for step in (0.25, 0.5, 0.75):
            point = QPointF(center.x() + dx * step, center.y() + dy * step)
            offset = QPointF(normal_x * spacing * 1.65, normal_y * spacing * 1.65)
            painter.drawLine(point - offset, point + offset)

    @staticmethod
    def _port_point(area: QRectF, port: Port) -> QPointF:
        center = area.center()
        return {
            Port.NORTH: QPointF(center.x(), area.top()),
            Port.EAST: QPointF(area.right(), center.y()),
            Port.SOUTH: QPointF(center.x(), area.bottom()),
            Port.WEST: QPointF(area.left(), center.y()),
        }[port]

    def _paint_selection(self, painter: QPainter) -> None:
        if self._selected_cell is None or not self._board.contains(self._selected_cell):
            return
        area = self._cell_rect(self._selected_cell).adjusted(2.5, 2.5, -2.5, -2.5)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(_ACCENT, 2.4, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(area, 5.0, 5.0)

    def _cell_rect(self, cell: CellCoord) -> QRectF:
        cell_width = self._grid_rect.width() / self._board.cols
        cell_height = self._grid_rect.height() / self._board.rows
        return QRectF(
            self._grid_rect.left() + cell.col * cell_width,
            self._grid_rect.top() + cell.row * cell_height,
            cell_width,
            cell_height,
        )

    def _paint_labels(self, painter: QPainter) -> None:
        font = QFont(painter.font())
        font.setPointSize(8)
        painter.setFont(font)
        painter.setPen(_CHALK_MUTED)
        cell_width = self._grid_rect.width() / self._board.cols
        cell_height = self._grid_rect.height() / self._board.rows
        if cell_width >= 28:
            for col in range(self._board.cols):
                area = QRectF(
                    self._grid_rect.left() + col * cell_width,
                    self._grid_rect.top() - 27,
                    cell_width,
                    18,
                )
                painter.drawText(area, Qt.AlignmentFlag.AlignCenter, str(col + 1))
        if cell_height >= 24:
            for row in range(self._board.rows):
                area = QRectF(
                    self._grid_rect.left() - 35,
                    self._grid_rect.top() + row * cell_height,
                    24,
                    cell_height,
                )
                painter.drawText(area, Qt.AlignmentFlag.AlignCenter, str(row + 1))

    def _fitted_grid_rect(self) -> QRectF:
        available_width = max(0.0, self.width() - _BOARD_INSET * 2)
        available_height = max(0.0, self.height() - _BOARD_INSET * 2)
        if available_width == 0.0 or available_height == 0.0:
            return QRectF()
        cell_size = min(available_width / self._board.cols, available_height / self._board.rows)
        width = cell_size * self._board.cols
        height = cell_size * self._board.rows
        return QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)

    def _cell_at(self, point: QPointF) -> CellCoord | None:
        if not self._grid_rect.contains(point):
            return None
        col = min(
            int((point.x() - self._grid_rect.left()) * self._board.cols / self._grid_rect.width()),
            self._board.cols - 1,
        )
        row = min(
            int((point.y() - self._grid_rect.top()) * self._board.rows / self._grid_rect.height()),
            self._board.rows - 1,
        )
        return CellCoord(row=row, col=col)


class WhiteboardWindow(QMainWindow):
    """Top-level level editor window."""

    def __init__(self) -> None:
        super().__init__()
        self._board = BoardDraft()
        self._active_tool: PrimitiveKind | str = PrimitiveKind.RAIL
        self._selected_cell: CellCoord | None = None
        self._updating_inspector = False
        self._draft_path: Path | None = None
        self._solver_thread: _SolverThread | None = None
        self._solver_result: SolverResult | None = None
        self._solver_solutions: list[SolverSolution] = []
        self._solution_index = -1
        self._solving_level: Level | None = None
        self._solver_stop_pending = False
        self._solver_paused = False
        self._search_started_at: float | None = None
        self._search_paused_at: float | None = None
        self._last_solver_progress: SolverProgress | None = None
        self.setWindowTitle("Railbound Whiteboard")
        self.resize(1420, 860)
        self.setMinimumSize(980, 640)
        self.setStyleSheet(_WINDOW_STYLE)

        root = QWidget()
        root.setObjectName("windowRoot")
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self._build_header())
        root_layout.addWidget(self._build_workspace(), stretch=1)
        self.setCentralWidget(root)
        self._sync_controls()
        self._update_inspector()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Avoid destroying a worker thread during an active search."""
        if self._solver_thread is not None and self._solver_thread.isRunning():
            self.statusBar().showMessage("Stop the active search before closing the window.")
            event.ignore()
            return
        super().closeEvent(event)

    def _build_header(self) -> QWidget:
        header = QFrame()
        header.setObjectName("header")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(28, 18, 28, 18)
        layout.setSpacing(14)

        title_column = QVBoxLayout()
        title_column.setSpacing(1)
        brand = QLabel("RAILBOUND  /  WHITEBOARD")
        brand.setObjectName("brand")
        subtitle = QLabel("Compose a level, then calculate its route")
        subtitle.setObjectName("subtitle")
        title_column.addWidget(brand)
        title_column.addWidget(subtitle)
        layout.addLayout(title_column)
        layout.addStretch()

        self._grid_badge = QLabel()
        self._grid_badge.setObjectName("gridBadge")
        layout.addWidget(self._grid_badge)

        self._new_button = QPushButton("New")
        self._new_button.clicked.connect(self._new_drawing)
        layout.addWidget(self._new_button)
        self._load_button = QPushButton("Load drawing…")
        self._load_button.clicked.connect(self._load_drawing)
        layout.addWidget(self._load_button)
        self._save_button = QPushButton("Save drawing…")
        self._save_button.clicked.connect(self._save_drawing)
        layout.addWidget(self._save_button)
        self._edit_button = QPushButton("Edit level")
        self._edit_button.clicked.connect(self._resume_editing)
        self._edit_button.setEnabled(False)
        layout.addWidget(self._edit_button)
        self._solve_button = QPushButton("Solve")
        self._solve_button.setObjectName("calculateButton")
        self._solve_button.setToolTip("Find and retain every verified solution")
        self._solve_button.clicked.connect(self._solve_level)
        layout.addWidget(self._solve_button)
        return header

    def _build_workspace(self) -> QWidget:
        workspace = QWidget()
        layout = QHBoxLayout(workspace)
        layout.setContentsMargins(24, 20, 24, 24)
        layout.setSpacing(14)
        layout.addWidget(self._build_palette())

        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(14)

        controls = QHBoxLayout()
        controls.setSpacing(10)
        controls.addWidget(self._label("ROWS"))
        self._rows_input = self._dimension_input(self._board.rows)
        controls.addWidget(self._rows_input)
        controls.addSpacing(8)
        controls.addWidget(self._label("COLUMNS"))
        self._cols_input = self._dimension_input(self._board.cols)
        controls.addWidget(self._cols_input)
        controls.addSpacing(8)
        controls.addWidget(self._label("AVAILABLE RAILS"))
        self._rail_budget_input = QSpinBox()
        self._rail_budget_input.setRange(0, _MAX_GRID_SIZE * _MAX_GRID_SIZE)
        self._rail_budget_input.setValue(self._board.rail_budget)
        self._rail_budget_input.valueChanged.connect(self._rail_budget_changed)
        controls.addWidget(self._rail_budget_input)
        controls.addStretch()
        self._board_meta = QLabel()
        self._board_meta.setObjectName("boardMeta")
        controls.addWidget(self._board_meta)
        center_layout.addLayout(controls)

        canvas_frame = QFrame()
        canvas_frame.setObjectName("canvasFrame")
        canvas_layout = QVBoxLayout(canvas_frame)
        canvas_layout.setContentsMargins(1, 1, 1, 1)
        self._canvas = SketchBoard(self._board)
        canvas_layout.addWidget(self._canvas)

        hint = QLabel("Left: place/select  ·  Drag: rotate  ·  Right: erase")
        hint.setObjectName("hint")
        hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        hint.setParent(self._canvas)
        hint.adjustSize()
        hint.move(18, 18)
        self._hint = hint
        center_layout.addWidget(canvas_frame, stretch=1)

        solution_controls = QHBoxLayout()
        self._previous_solution_button = QPushButton("← Previous")
        self._previous_solution_button.clicked.connect(self._show_previous_solution)
        solution_controls.addWidget(self._previous_solution_button)
        self._solution_position = QLabel("No solutions yet")
        self._solution_position.setObjectName("boardMeta")
        solution_controls.addWidget(self._solution_position)
        self._next_solution_button = QPushButton("Next →")
        self._next_solution_button.clicked.connect(self._show_next_solution)
        solution_controls.addWidget(self._next_solution_button)
        solution_controls.addStretch()
        center_layout.addLayout(solution_controls)

        search_controls = QHBoxLayout()
        search_controls.setSpacing(10)
        self._auto_continue_checkbox = QCheckBox("Auto continue")
        self._auto_continue_checkbox.setToolTip(
            "Continue through route batches until paused, stopped, or solved"
        )
        self._auto_continue_checkbox.toggled.connect(self._auto_continue_changed)
        search_controls.addWidget(self._auto_continue_checkbox)
        search_controls.addStretch()
        self._search_progress = QProgressBar()
        self._search_progress.setRange(0, 0)
        self._search_progress.setTextVisible(False)
        self._search_progress.setFixedWidth(130)
        self._search_progress.hide()
        search_controls.addWidget(self._search_progress)
        self._pause_button = QPushButton("Pause")
        self._pause_button.setToolTip(
            f"Pause after the current batch of {PLANNING_STATES_PER_BATCH:,} route states"
        )
        self._pause_button.clicked.connect(self._pause_solver)
        search_controls.addWidget(self._pause_button)
        self._continue_button = QPushButton("Continue search")
        self._continue_button.setToolTip("Resume search using the current Auto continue setting")
        self._continue_button.clicked.connect(self._continue_solver)
        self._continue_button.hide()
        search_controls.addWidget(self._continue_button)
        self._stop_button = QPushButton("Stop search")
        self._stop_button.clicked.connect(self._stop_solver)
        search_controls.addWidget(self._stop_button)
        center_layout.addLayout(search_controls)
        layout.addWidget(center, stretch=1)
        self._inspector_panel = self._build_inspector()
        layout.addWidget(self._inspector_panel)

        self._rows_input.valueChanged.connect(self._resize_board)
        self._cols_input.valueChanged.connect(self._resize_board)
        self._canvas.hovered_cell_changed.connect(self._hover_changed)
        self._canvas.cell_clicked.connect(self._cell_clicked)
        self._canvas.cell_erase_requested.connect(self._erase_cell)
        self._canvas.item_rotated.connect(self._item_rotated)
        self._update_solution_controls()
        return workspace

    def _build_palette(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("sidePanel")
        panel.setFixedWidth(180)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 16, 14, 16)
        layout.setSpacing(9)

        title = QLabel("PRIMITIVES")
        title.setObjectName("panelTitle")
        layout.addWidget(title)
        note = QLabel("Choose a tool, then click an empty cell.")
        note.setObjectName("panelNote")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addSpacing(5)

        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(True)
        tools: tuple[tuple[str, str], ...] = (
            (PrimitiveKind.OBSTACLE.value, "▰  Obstacle"),
            (PrimitiveKind.STATION.value, "♟  Passenger station"),
            (PrimitiveKind.EXCLUDED.value, "⊘  Exclude from search"),
            (PrimitiveKind.RAIL.value, "═  Empty rail"),
            (PrimitiveKind.BUTTON.value, "●  Button rail"),
            (PrimitiveKind.SWITCH.value, "⑂  Channel switch"),
            (PrimitiveKind.GATE.value, "▥  Gate rail"),
            (PrimitiveKind.GOAL.value, "◎  Goal rail"),
            (PrimitiveKind.WAGON.value, "▣  Wagon rail"),
            (PrimitiveKind.TUNNEL.value, "◉  Tunnel exit"),
            ("eraser", "×  Eraser"),
        )
        self._tool_ids: dict[int, PrimitiveKind | str] = {}
        for tool_id, (kind, label) in enumerate(tools):
            button = QPushButton(label)
            button.setObjectName("toolButton")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            self._tool_group.addButton(button, tool_id)
            self._tool_ids[tool_id] = PrimitiveKind(kind) if kind != "eraser" else kind
            layout.addWidget(button)
            if kind == PrimitiveKind.RAIL.value:
                button.setChecked(True)
        self._tool_group.idClicked.connect(self._tool_changed)
        layout.addStretch()

        tip = QLabel("Existing objects are selected first. Erase one before replacing it.")
        tip.setObjectName("panelNote")
        tip.setWordWrap(True)
        layout.addWidget(tip)
        self._palette_panel = panel
        return panel

    def _build_inspector(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("sidePanel")
        panel.setFixedWidth(236)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 16, 14, 16)
        layout.setSpacing(10)

        title = QLabel("SELECTION")
        title.setObjectName("panelTitle")
        layout.addWidget(title)
        self._selection_label = QLabel("Nothing selected")
        self._selection_label.setObjectName("panelNote")
        layout.addWidget(self._selection_label)
        self._inspector_note = QLabel("Place or select a primitive to edit it here.")
        self._inspector_note.setObjectName("panelNote")
        self._inspector_note.setWordWrap(True)
        layout.addWidget(self._inspector_note)

        self._rail_editor = QWidget()
        rail_layout = QVBoxLayout(self._rail_editor)
        rail_layout.setContentsMargins(0, 3, 0, 0)
        rail_layout.setSpacing(7)
        self._rail_ports_label = self._label("OPEN DIRECTIONS · SELECT 2 OR 3")
        rail_layout.addWidget(self._rail_ports_label)
        port_grid = QGridLayout()
        port_grid.setSpacing(5)
        positions = {
            Port.NORTH: (0, 1),
            Port.WEST: (1, 0),
            Port.EAST: (1, 2),
            Port.SOUTH: (2, 1),
        }
        self._port_buttons: dict[Port, QPushButton] = {}
        for port, (row, col) in positions.items():
            button = QPushButton(port.value)
            button.setObjectName("portButton")
            button.setCheckable(True)
            button.clicked.connect(
                lambda checked, selected_port=port: self._rail_port_toggled(selected_port, checked)
            )
            self._port_buttons[port] = button
            port_grid.addWidget(button, row, col)
        rail_layout.addLayout(port_grid)
        self._connection_label = self._label("ACTIVE CONNECTION")
        rail_layout.addWidget(self._connection_label)
        self._rail_connection = QComboBox()
        self._rail_connection.currentIndexChanged.connect(self._rail_connection_changed)
        rail_layout.addWidget(self._rail_connection)
        layout.addWidget(self._rail_editor)

        self._device_editor = QWidget()
        device_layout = QVBoxLayout(self._device_editor)
        device_layout.setContentsMargins(0, 3, 0, 0)
        device_layout.setSpacing(7)
        self._device_tracks_label = self._label("TRACK SIDES")
        device_layout.addWidget(self._device_tracks_label)
        self._device_first_port = self._direction_combo()
        self._device_second_port = self._direction_combo()
        self._device_first_port.currentIndexChanged.connect(self._device_changed)
        self._device_second_port.currentIndexChanged.connect(self._device_changed)
        device_layout.addWidget(self._device_first_port)
        device_layout.addWidget(self._device_second_port)
        device_layout.addWidget(self._label("CHANNEL"))
        self._device_channel = QComboBox()
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            self._device_channel.addItem(letter, letter)
        self._device_channel.currentIndexChanged.connect(self._device_changed)
        device_layout.addWidget(self._device_channel)
        self._gate_state_label = self._label("INITIAL GATE STATE")
        device_layout.addWidget(self._gate_state_label)
        self._gate_initial_state = QComboBox()
        self._gate_initial_state.addItem("Closed", "closed")
        self._gate_initial_state.addItem("Open", "open")
        self._gate_initial_state.currentIndexChanged.connect(self._device_changed)
        device_layout.addWidget(self._gate_initial_state)
        layout.addWidget(self._device_editor)

        self._goal_editor = QWidget()
        goal_layout = QVBoxLayout(self._goal_editor)
        goal_layout.setContentsMargins(0, 3, 0, 0)
        goal_layout.setSpacing(7)
        goal_layout.addWidget(self._label("GOAL ENTRY"))
        self._goal_port = self._direction_combo()
        self._goal_port.currentIndexChanged.connect(self._goal_changed)
        goal_layout.addWidget(self._goal_port)
        layout.addWidget(self._goal_editor)

        self._wagon_editor = QWidget()
        wagon_layout = QVBoxLayout(self._wagon_editor)
        wagon_layout.setContentsMargins(0, 3, 0, 0)
        wagon_layout.setSpacing(7)
        wagon_layout.addWidget(self._label("WAGON DIRECTION"))
        self._wagon_direction = self._direction_combo()
        self._wagon_direction.currentIndexChanged.connect(self._wagon_changed)
        wagon_layout.addWidget(self._wagon_direction)
        wagon_layout.addWidget(self._label("WAGON NUMBER"))
        self._wagon_number = QSpinBox()
        self._wagon_number.setRange(1, 99)
        self._wagon_number.valueChanged.connect(self._wagon_changed)
        wagon_layout.addWidget(self._wagon_number)
        layout.addWidget(self._wagon_editor)

        self._station_editor = QWidget()
        station_layout = QVBoxLayout(self._station_editor)
        station_layout.setContentsMargins(0, 3, 0, 0)
        station_layout.addWidget(self._label("NEIGHBOURING RAIL"))
        self._station_direction = self._direction_combo()
        self._station_direction.currentIndexChanged.connect(self._station_changed)
        station_layout.addWidget(self._station_direction)
        station_layout.addWidget(self._label("WAGON NUMBER"))
        self._station_number = QSpinBox()
        self._station_number.setRange(1, 99)
        self._station_number.valueChanged.connect(self._station_changed)
        station_layout.addWidget(self._station_number)
        layout.addWidget(self._station_editor)

        self._tunnel_editor = QWidget()
        tunnel_layout = QVBoxLayout(self._tunnel_editor)
        tunnel_layout.setContentsMargins(0, 3, 0, 0)
        tunnel_layout.setSpacing(7)
        tunnel_layout.addWidget(self._label("TUNNEL PAIR"))
        self._tunnel_pair = QComboBox()
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            self._tunnel_pair.addItem(letter, letter)
        self._tunnel_pair.currentIndexChanged.connect(self._tunnel_changed)
        tunnel_layout.addWidget(self._tunnel_pair)
        tunnel_layout.addWidget(self._label("TRACK SIDE"))
        self._tunnel_port = self._direction_combo()
        self._tunnel_port.currentIndexChanged.connect(self._tunnel_changed)
        tunnel_layout.addWidget(self._tunnel_port)
        layout.addWidget(self._tunnel_editor)
        layout.addStretch()
        return panel

    @staticmethod
    def _label(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("fieldLabel")
        return label

    @staticmethod
    def _dimension_input(value: int) -> QSpinBox:
        spin_box = QSpinBox()
        spin_box.setRange(1, _MAX_GRID_SIZE)
        spin_box.setValue(value)
        spin_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return spin_box

    @staticmethod
    def _direction_combo() -> QComboBox:
        combo = QComboBox()
        for port in _PORT_ORDER:
            combo.addItem(_PORT_LABELS[port], port.value)
        return combo

    def _resize_board(self) -> None:
        try:
            self._board.resize(self._rows_input.value(), self._cols_input.value())
        except ValueError:
            self._sync_controls()
            return
        if self._selected_cell is not None and not self._board.contains(self._selected_cell):
            self._select_cell(None)
        self._sync_controls()
        self._canvas.board_resized()

    def _rail_budget_changed(self, value: int) -> None:
        self._board.rail_budget = value
        self._sync_controls()

    def _sync_controls(self) -> None:
        self._rows_input.blockSignals(True)
        self._cols_input.blockSignals(True)
        self._rows_input.setMinimum(self._board.minimum_rows)
        self._cols_input.setMinimum(self._board.minimum_cols)
        self._rows_input.setValue(self._board.rows)
        self._cols_input.setValue(self._board.cols)
        self._rail_budget_input.blockSignals(True)
        self._rail_budget_input.setValue(self._board.rail_budget)
        self._rail_budget_input.blockSignals(False)
        self._rows_input.blockSignals(False)
        self._cols_input.blockSignals(False)
        self._grid_badge.setText(f"{self._board.rows} × {self._board.cols} GRID")
        self._board_meta.setText(
            f"{len(self._board.occupied_cells)} objects  ·  "
            f"{self._board.rows * self._board.cols} cells"
        )

    def _tool_changed(self, tool_id: int) -> None:
        self._active_tool = self._tool_ids[tool_id]
        tool_name = (
            self._active_tool.value
            if isinstance(self._active_tool, PrimitiveKind)
            else self._active_tool
        )
        self.statusBar().showMessage(f"{tool_name.title()} tool selected", 1800)

    def _cell_clicked(self, cell: CellCoord) -> None:
        if self._active_tool == "eraser":
            self._erase_cell(cell)
            return
        existing = self._board.item_at(cell)
        if existing is not None:
            self._select_cell(cell)
            return
        if self._active_tool is PrimitiveKind.OBSTACLE:
            item = ObstacleTile()
        elif self._active_tool is PrimitiveKind.STATION:
            item = StationTile()
        elif self._active_tool is PrimitiveKind.EXCLUDED:
            item = ExcludedTile()
        elif self._active_tool is PrimitiveKind.RAIL:
            item = RailTile()
        elif self._active_tool is PrimitiveKind.BUTTON:
            item = ButtonRailTile()
        elif self._active_tool is PrimitiveKind.SWITCH:
            item = SwitchRailTile()
        elif self._active_tool is PrimitiveKind.GATE:
            item = GateRailTile()
        elif self._active_tool is PrimitiveKind.GOAL:
            item = GoalRailTile()
        elif self._active_tool is PrimitiveKind.WAGON:
            item = WagonRailTile()
        elif self._active_tool is PrimitiveKind.TUNNEL:
            pair_id = self._next_tunnel_pair()
            if pair_id is None:
                self.statusBar().showMessage("All tunnel letters already have two exits", 4000)
                return
            item = TunnelTile(pair_id=pair_id)
        else:
            return
        self._board.place(cell, item)
        self._select_cell(cell)
        self._board_changed()

    def _erase_cell(self, cell: CellCoord) -> None:
        self._board.remove(cell)
        if self._selected_cell == cell:
            self._select_cell(None)
        self._board_changed()

    def _item_rotated(self, cell: CellCoord, item: BoardItem) -> None:
        if self._board.item_at(cell) is None:
            return
        self._board.place(cell, item)
        self._board_changed()

    def _select_cell(self, cell: CellCoord | None) -> None:
        self._selected_cell = cell
        self._canvas.select_cell(cell)
        self._update_inspector()

    def _board_changed(self) -> None:
        self._sync_controls()
        self._canvas.board_changed()
        self._update_inspector()

    def _update_inspector(self) -> None:
        self._updating_inspector = True
        try:
            item = (
                self._board.item_at(self._selected_cell)
                if self._selected_cell is not None
                else None
            )
            self._rail_editor.setVisible(
                isinstance(item, (RailTile, ButtonRailTile, SwitchRailTile))
            )
            self._device_editor.setVisible(
                isinstance(item, (ButtonRailTile, GateRailTile, SwitchRailTile))
            )
            self._station_editor.setVisible(isinstance(item, StationTile))
            self._rail_ports_label.setText(
                "THREE SIDES · ROTATE TO CHANGE"
                if isinstance(item, SwitchRailTile)
                else "OPEN DIRECTIONS · SELECT 2 OR 3"
            )
            self._device_tracks_label.setVisible(isinstance(item, GateRailTile))
            self._device_first_port.setVisible(isinstance(item, GateRailTile))
            self._device_second_port.setVisible(isinstance(item, GateRailTile))
            self._gate_state_label.setVisible(isinstance(item, GateRailTile))
            self._gate_initial_state.setVisible(isinstance(item, GateRailTile))
            self._goal_editor.setVisible(isinstance(item, GoalRailTile))
            self._wagon_editor.setVisible(isinstance(item, WagonRailTile))
            self._tunnel_editor.setVisible(isinstance(item, TunnelTile))
            if self._selected_cell is None:
                self._selection_label.setText("Nothing selected")
            else:
                self._selection_label.setText(
                    f"Row {self._selected_cell.row + 1}, column {self._selected_cell.col + 1}"
                )

            if isinstance(item, (RailTile, ButtonRailTile, SwitchRailTile)):
                self._inspector_note.setText(
                    "Enable two or three exits and select the junction route. "
                    "The button activates when a wagon enters it."
                    if isinstance(item, ButtonRailTile)
                    else "Select the initial route and channel. A matching button toggles the switch."
                    if isinstance(item, SwitchRailTile)
                    else "Enable two or three exits. A junction retains its primary route."
                )
                for port, button in self._port_buttons.items():
                    button.setChecked(port in item.ports)
                    button.setEnabled(not isinstance(item, SwitchRailTile))
                self._refresh_connection_options(item.ports, item.connection)
                if isinstance(item, (ButtonRailTile, SwitchRailTile)):
                    self._device_channel.setCurrentIndex(
                        self._device_channel.findData(item.channel)
                    )
            elif isinstance(item, GateRailTile):
                self._inspector_note.setText(
                    "A closed gate holds wagons on the previous rail until opened."
                )
                self._device_first_port.setCurrentIndex(
                    self._device_first_port.findData(item.ports[0].value)
                )
                self._device_second_port.setCurrentIndex(
                    self._device_second_port.findData(item.ports[1].value)
                )
                self._device_channel.setCurrentIndex(self._device_channel.findData(item.channel))
                self._gate_initial_state.setCurrentIndex(
                    self._gate_initial_state.findData(item.initial_state)
                )
            elif isinstance(item, GoalRailTile):
                self._inspector_note.setText(
                    "The arrow names the side from which the goal is entered."
                )
                self._goal_port.setCurrentIndex(self._goal_port.findData(item.port.value))
            elif isinstance(item, WagonRailTile):
                self._inspector_note.setText(
                    "Set the wagon's starting direction and visible number."
                )
                self._wagon_direction.setCurrentIndex(
                    self._wagon_direction.findData(item.direction.value)
                )
                self._wagon_number.setValue(item.number)
            elif isinstance(item, TunnelTile):
                self._inspector_note.setText(
                    "Match two exits by letter. The track side faces the adjacent rail."
                )
                self._tunnel_pair.setCurrentIndex(self._tunnel_pair.findData(item.pair_id))
                self._tunnel_port.setCurrentIndex(self._tunnel_port.findData(item.port.value))
            elif isinstance(item, StationTile):
                self._inspector_note.setText(
                    "The numbered wagon must visit the indicated rail and pauses there for two ticks."
                )
                self._station_direction.setCurrentIndex(
                    self._station_direction.findData(item.direction.value)
                )
                self._station_number.setValue(item.number)
            elif isinstance(item, ObstacleTile):
                self._inspector_note.setText("Obstacle · this cell is blocked.")
            elif isinstance(item, ExcludedTile):
                self._inspector_note.setText(
                    "Excluded · the solver will never place a rail in this cell."
                )
            else:
                self._inspector_note.setText("Place or select a primitive to edit it here.")
        finally:
            self._updating_inspector = False

    def _selected_item(self) -> BoardItem | None:
        if self._selected_cell is None:
            return None
        return self._board.item_at(self._selected_cell)

    def _rail_port_toggled(self, changed_port: Port, checked: bool) -> None:
        if self._updating_inspector:
            return
        item = self._selected_item()
        if not isinstance(item, (RailTile, ButtonRailTile)):
            return
        selected = [port for port in _PORT_ORDER if self._port_buttons[port].isChecked()]
        if len(selected) > 3 or len(selected) < 2:
            self._port_buttons[changed_port].setChecked(not checked)
            return
        connection = item.connection
        if any(port not in selected for port in connection) or not self._connection_is_valid(
            tuple(selected), connection
        ):
            connection = self._default_connection(tuple(selected))
        if isinstance(item, ButtonRailTile):
            self._replace_selected(
                ButtonRailTile(ports=tuple(selected), connection=connection, channel=item.channel)
            )
        else:
            self._replace_selected(RailTile(tuple(selected), connection))

    def _refresh_connection_options(
        self, ports: tuple[Port, ...], connection: tuple[Port, Port]
    ) -> None:
        self._rail_connection.blockSignals(True)
        self._rail_connection.clear()
        selected_index = 0
        for first, second in combinations(ports, 2):
            if not self._connection_is_valid(ports, (first, second)):
                continue
            label = f"{first.value} ↔ {second.value}"
            value = f"{first.value}:{second.value}"
            self._rail_connection.addItem(label, value)
            if frozenset((first, second)) == frozenset(connection):
                selected_index = self._rail_connection.count() - 1
        self._rail_connection.setCurrentIndex(selected_index)
        self._rail_connection.blockSignals(False)
        has_primary_route = len(ports) >= 3
        self._connection_label.setVisible(has_primary_route)
        self._rail_connection.setVisible(has_primary_route)

    def _rail_connection_changed(self) -> None:
        if self._updating_inspector or self._rail_connection.currentData() is None:
            return
        item = self._selected_item()
        if not isinstance(item, (RailTile, ButtonRailTile, SwitchRailTile)):
            return
        first, second = str(self._rail_connection.currentData()).split(":")
        connection = (Port(first), Port(second))
        if isinstance(item, ButtonRailTile):
            self._replace_selected(
                ButtonRailTile(ports=item.ports, connection=connection, channel=item.channel)
            )
        elif isinstance(item, SwitchRailTile):
            self._replace_selected(
                SwitchRailTile(ports=item.ports, connection=connection, channel=item.channel)
            )
        else:
            self._replace_selected(RailTile(item.ports, connection))

    def _device_changed(self) -> None:
        if self._updating_inspector:
            return
        item = self._selected_item()
        if isinstance(item, ButtonRailTile):
            self._replace_selected(
                ButtonRailTile(
                    ports=item.ports,
                    connection=item.connection,
                    channel=str(self._device_channel.currentData()),
                )
            )
            return
        if isinstance(item, SwitchRailTile):
            self._replace_selected(
                SwitchRailTile(
                    ports=item.ports,
                    connection=item.connection,
                    channel=str(self._device_channel.currentData()),
                )
            )
            return
        if not isinstance(item, GateRailTile):
            return
        first = Port(str(self._device_first_port.currentData()))
        second = Port(str(self._device_second_port.currentData()))
        if first == second:
            self._update_inspector()
            return
        ports = (first, second)
        channel = str(self._device_channel.currentData())
        initial_state = cast(Literal["open", "closed"], str(self._gate_initial_state.currentData()))
        self._replace_selected(
            GateRailTile(ports=ports, channel=channel, initial_state=initial_state)
        )

    def _goal_changed(self) -> None:
        if self._updating_inspector:
            return
        if isinstance(self._selected_item(), GoalRailTile):
            self._replace_selected(GoalRailTile(Port(str(self._goal_port.currentData()))))

    def _wagon_changed(self) -> None:
        if self._updating_inspector:
            return
        if isinstance(self._selected_item(), WagonRailTile):
            self._replace_selected(
                WagonRailTile(
                    direction=Port(str(self._wagon_direction.currentData())),
                    number=self._wagon_number.value(),
                )
            )

    def _station_changed(self) -> None:
        if self._updating_inspector or not isinstance(self._selected_item(), StationTile):
            return
        self._replace_selected(
            StationTile(
                direction=Port(str(self._station_direction.currentData())),
                number=self._station_number.value(),
            )
        )

    def _next_tunnel_pair(self) -> str | None:
        counts = {letter: 0 for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
        for cell in self._board.occupied_cells:
            item = self._board.item_at(cell)
            if isinstance(item, TunnelTile):
                counts[item.pair_id] += 1
        return next((letter for letter, count in counts.items() if count == 1), None) or next(
            (letter for letter, count in counts.items() if count == 0), None
        )

    def _tunnel_changed(self) -> None:
        if self._updating_inspector or self._selected_cell is None:
            return
        if not isinstance(self._selected_item(), TunnelTile):
            return
        pair_id = str(self._tunnel_pair.currentData())
        other_exits = sum(
            isinstance(item := self._board.item_at(cell), TunnelTile) and item.pair_id == pair_id
            for cell in self._board.occupied_cells
            if cell != self._selected_cell
        )
        if other_exits >= 2:
            self.statusBar().showMessage(f"Tunnel {pair_id} already has two exits", 4000)
            self._update_inspector()
            return
        self._replace_selected(
            TunnelTile(pair_id=pair_id, port=Port(str(self._tunnel_port.currentData())))
        )

    def _replace_selected(self, item: BoardItem) -> None:
        if self._selected_cell is None:
            return
        self._board.place(self._selected_cell, item)
        self._board_changed()

    @staticmethod
    def _connection_is_valid(ports: tuple[Port, ...], connection: tuple[Port, Port]) -> bool:
        if not all(port in ports for port in connection):
            return False
        return (
            len(ports) != 3
            or next(port for port in ports if _OPPOSITE_PORT[port] not in ports) in connection
        )

    @classmethod
    def _default_connection(cls, ports: tuple[Port, ...]) -> tuple[Port, Port]:
        return cast(
            tuple[Port, Port],
            next(
                pair
                for pair in combinations(ports, 2)
                if cls._connection_is_valid(ports, cast(tuple[Port, Port], pair))
            ),
        )

    def _save_drawing(self) -> None:
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Save whiteboard drawing",
            str(self._draft_path or Path("level-drawing.json")),
            "Whiteboard drawings (*.json)",
        )
        if not selected:
            return
        path = Path(selected).with_suffix(".json")
        try:
            save_board_draft(self._board, path)
        except (OSError, TypeError, ValueError) as error:
            self._show_error(f"Could not save drawing: {error}")
            return
        self._draft_path = path
        self.statusBar().showMessage(f"Saved drawing to {path}", 5000)

    def _new_drawing(self) -> None:
        if self._solver_thread is not None:
            return
        self._draft_path = None
        self._board = BoardDraft()
        self._selected_cell = None
        self._active_tool = PrimitiveKind.RAIL
        self._solving_level = None
        self._solver_stop_pending = False
        for tool_id, tool in self._tool_ids.items():
            if tool is PrimitiveKind.RAIL:
                button = self._tool_group.button(tool_id)
                if button is not None:
                    button.setChecked(True)
                break
        self._canvas.set_board(self._board)
        self._resume_editing()
        self._sync_controls()
        self._update_inspector()
        self.statusBar().showMessage("Started a new drawing", 3000)

    def _load_drawing(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Load whiteboard drawing",
            str(self._draft_path.parent if self._draft_path is not None else Path.cwd()),
            "Whiteboard drawings (*.json)",
        )
        if not selected:
            return
        path = Path(selected)
        try:
            board = load_board_draft(path)
        except (OSError, TypeError, ValueError) as error:
            self._show_error(f"Could not load drawing: {error}")
            return
        if any(
            isinstance(item := board.item_at(cell), RailTile) and len(item.ports) == 4
            for cell in board.occupied_cells
        ):
            self._show_error(
                "This drawing contains a reserved four-way rail, which is not available "
                "in the current editor ruleset."
            )
            return
        self._draft_path = path
        self._board = board
        self._selected_cell = None
        self._canvas.set_board(board)
        self._resume_editing()
        self._sync_controls()
        self._update_inspector()
        self.statusBar().showMessage(f"Loaded drawing from {path}", 5000)

    def _solve_level(self) -> None:
        if self._solver_thread is not None:
            return
        try:
            level = formalize_board(self._board)
        except ValueError as error:
            self._show_error(f"The drawing cannot be solved yet: {error}")
            return
        minimum_rails = minimum_required_rails(level)
        if minimum_rails > self._board.rail_budget:
            self._show_error(
                f"This drawing needs at least {minimum_rails} available rails; "
                f"the current budget is {self._board.rail_budget}."
            )
            return
        self._solver_result = None
        self._solver_solutions.clear()
        self._solution_index = -1
        self._solving_level = level
        self._solver_stop_pending = False
        self._solver_paused = False
        self._continue_button.hide()
        self._search_started_at = monotonic()
        self._search_paused_at = None
        self._last_solver_progress = None
        self._canvas.set_solution(None)
        self._set_editor_locked(True)
        auto_excluded = len(level.buildable_cells) - len(searchable_buildable_cells(level))
        suffix = f" · {auto_excluded} unreachable cell(s) skipped" if auto_excluded else ""
        self._solution_position.setText(f"Constructing a connected solution…{suffix}")
        self._search_progress.show()

        thread = _SolverThread(level, self)
        thread.set_auto_continue(self._auto_continue_checkbox.isChecked())
        thread.progress.connect(self._solver_progressed)
        thread.solution_found.connect(self._solver_solution_found)
        thread.planning_limit_reached.connect(self._solver_limit_reached)
        thread.result_ready.connect(self._solver_completed)
        thread.failed.connect(self._solver_failed)
        thread.finished.connect(self._solver_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._solver_thread = thread
        self._update_solution_controls()
        thread.start()

    @Slot(object)
    def _solver_progressed(self, progress: object) -> None:
        if not isinstance(progress, SolverProgress):
            return
        self._last_solver_progress = progress
        elapsed = (
            monotonic() - self._search_started_at if self._search_started_at is not None else 0.0
        )
        budget = self._solving_level.rail_inventory.total_budget if self._solving_level else None
        if progress.target_rail_count is None:
            rail_count = len(progress.placement.rails)
            if progress.outcome in {
                CandidateOutcome.EXPLORING,
                CandidateOutcome.BRANCH_PRUNED,
            }:
                total = f"/{budget}" if budget is not None else ""
                stage = f" · building partial graph {rail_count}{total} rail(s)"
            elif progress.outcome is CandidateOutcome.FAILED:
                stage = f" · rejected candidate {rail_count} rail(s)"
            elif progress.outcome is CandidateOutcome.SUCCEEDED:
                stage = f" · verified candidate {rail_count} rail(s)"
            else:
                stage = f" · rejected optimization trial {rail_count} rail(s)"
        elif budget is not None:
            stage = f" · rail layer {progress.rail_layer}/{budget}"
        else:
            stage = ""
        message = (
            f"{self._duration_text(elapsed)} · {progress.search_steps:,} states · "
            f"{progress.placements_considered:,} complete candidates{stage}"
        )
        if self._solver_solutions:
            self.statusBar().showMessage(message)
        else:
            self._solution_position.setText(message)

    @Slot(object)
    def _solver_solution_found(self, solution: object) -> None:
        if not isinstance(solution, SolverSolution) or solution in self._solver_solutions:
            return
        self._solver_solutions.append(solution)
        if self._solution_index < 0:
            self._solution_index = 0
            self._show_selected_solution()
        else:
            self._update_solution_controls()

    @Slot(int)
    def _solver_limit_reached(self, completed_batches: int) -> None:
        if (
            self._solver_thread is None
            or self._solver_stop_pending
            or not self._solver_thread.is_waiting_for_more()
        ):
            return
        self._solver_paused = True
        self._search_paused_at = monotonic()
        self._search_progress.hide()
        self._continue_button.show()
        self._update_solution_controls()
        explored = completed_batches * PLANNING_STATES_PER_BATCH
        if not self._solver_solutions:
            self._solution_position.setText(f"Paused · {explored:,} route states")
        self.statusBar().showMessage(
            f"Planning paused after {explored:,} route states. "
            "Continue resumes using the current Auto continue setting."
        )

    def _auto_continue_changed(self, checked: bool) -> None:
        thread = self._solver_thread
        if thread is None:
            return
        thread.set_auto_continue(checked)
        if checked and self._solver_paused and not thread.pause_requested():
            self._continue_solver()
        elif not self._solver_paused:
            mode = "on" if checked else "off"
            self.statusBar().showMessage(f"Automatic continuation {mode}")
        self._update_solution_controls()

    def _pause_solver(self) -> None:
        thread = self._solver_thread
        if thread is None or self._solver_paused or self._solver_stop_pending:
            return
        thread.request_pause()
        self._update_solution_controls()
        self.statusBar().showMessage("Pausing after the current route batch…")

    def _continue_solver(self) -> None:
        if self._solver_thread is None or not self._solver_paused:
            return
        self._solver_paused = False
        if self._search_started_at is not None and self._search_paused_at is not None:
            self._search_started_at += monotonic() - self._search_paused_at
        self._search_paused_at = None
        self._continue_button.hide()
        self._search_progress.show()
        if not self._solver_solutions:
            self._solution_position.setText("Continuing the search…")
        self.statusBar().showMessage("Continuing the search…")
        self._solver_thread.continue_search()
        self._update_solution_controls()

    @Slot(object)
    def _solver_completed(self, result: object) -> None:
        if not isinstance(result, SolverResult):
            return
        self._solver_paused = False
        self._search_paused_at = None
        self._continue_button.hide()
        self._solver_result = result
        self._solver_solutions = list(result.solutions)
        if self._solver_solutions:
            self._solution_index = min(
                max(self._solution_index, 0), len(self._solver_solutions) - 1
            )
            self._show_selected_solution()
        else:
            self._solution_index = -1
            self._canvas.set_solution(None)
        stats = result.statistics
        if result.status is SolverStatus.STOPPED:
            message = (
                f"Stopped after {stats.search_steps:,} search states in "
                f"{self._duration_text(stats.elapsed_seconds)} "
                f"({stats.placements_considered:,} complete candidates); "
                f"retained {len(result.solutions)} solution(s)."
            )
        elif result.solved:
            message = (
                f"Search complete in {self._duration_text(stats.elapsed_seconds)}: "
                f"{len(result.solutions)} verified solution(s), "
                f"{stats.search_steps:,} states explored."
            )
        elif result.status is SolverStatus.LIMIT_REACHED:
            message = "No verified solution within the current rail budget and search limits."
        else:
            message = "No valid solution exists within the rail budget."
        self.statusBar().showMessage(message)
        if not self._solver_solutions:
            self._solution_position.setText(message)
        self._solving_level = None

    @Slot(str)
    def _solver_failed(self, message: str) -> None:
        self._solver_paused = False
        self._search_paused_at = None
        self._continue_button.hide()
        self._solving_level = None
        self._show_error(f"Could not solve the drawing: {message}")

    @Slot()
    def _solver_thread_finished(self) -> None:
        self._solver_thread = None
        self._solver_stop_pending = False
        self._solver_paused = False
        self._continue_button.hide()
        self._search_started_at = None
        self._search_paused_at = None
        self._last_solver_progress = None
        self._search_progress.hide()
        self._set_editor_locked(bool(self._solver_solutions))
        self._update_solution_controls()

    def _stop_solver(self) -> None:
        if self._solver_thread is None:
            return
        self._solver_stop_pending = True
        self._solver_paused = False
        self._search_paused_at = None
        self._continue_button.hide()
        self._solver_thread.request_stop()
        self._update_solution_controls()
        progress = self._last_solver_progress
        searched = f" after {progress.search_steps:,} states" if progress is not None else ""
        if not self._solver_solutions:
            self._solution_position.setText(
                f"Stopping{searched} · retaining {len(self._solver_solutions)} solution(s)…"
            )

    def _show_previous_solution(self) -> None:
        if self._solution_index > 0:
            self._solution_index -= 1
            self._show_selected_solution()

    def _show_next_solution(self) -> None:
        if self._solution_index + 1 < len(self._solver_solutions):
            self._solution_index += 1
            self._show_selected_solution()

    def _show_selected_solution(self) -> None:
        if not (0 <= self._solution_index < len(self._solver_solutions)):
            return
        solution = self._solver_solutions[self._solution_index]
        self._canvas.set_solution(solution.placement)
        self._solution_position.setText(
            f"Solution {self._solution_index + 1} / {len(self._solver_solutions)} · "
            f"{len(solution.placement.rails)} rail(s) · "
            f"found in {self._duration_text(solution.elapsed_seconds)}"
        )
        self._update_solution_controls()

    def _update_solution_controls(self) -> None:
        count = len(self._solver_solutions)
        position = self._solution_index + 1 if self._solution_index >= 0 else 0
        thread = self._solver_thread
        self._previous_solution_button.setEnabled(position > 1)
        self._next_solution_button.setEnabled(0 < position < count)
        self._stop_button.setEnabled(thread is not None and not self._solver_stop_pending)
        self._continue_button.setEnabled(
            thread is not None and self._solver_paused and not self._solver_stop_pending
        )
        self._pause_button.setEnabled(
            thread is not None
            and not self._solver_paused
            and not self._solver_stop_pending
            and not thread.pause_requested()
        )
        self._edit_button.setEnabled(thread is None and bool(count))

    def _set_editor_locked(self, locked: bool) -> None:
        self._palette_panel.setEnabled(not locked)
        self._inspector_panel.setEnabled(not locked)
        self._rows_input.setEnabled(not locked)
        self._cols_input.setEnabled(not locked)
        self._rail_budget_input.setEnabled(not locked)
        self._new_button.setEnabled(not locked)
        self._load_button.setEnabled(not locked)
        self._solve_button.setEnabled(not locked)
        self._canvas.set_locked(locked)

    def _resume_editing(self) -> None:
        if self._solver_thread is not None:
            return
        self._solver_result = None
        self._solver_solutions.clear()
        self._solution_index = -1
        self._solver_paused = False
        self._continue_button.hide()
        self._canvas.set_solution(None)
        self._set_editor_locked(False)
        self._solution_position.setText("No solutions yet")
        self._update_solution_controls()

    def _show_error(self, message: str) -> None:
        QMessageBox.critical(self, "Railbound Whiteboard", message)

    @staticmethod
    def _duration_text(seconds: float) -> str:
        total_seconds = max(0, int(seconds))
        minutes, remaining_seconds = divmod(total_seconds, 60)
        hours, remaining_minutes = divmod(minutes, 60)
        if hours:
            return f"{hours:d}:{remaining_minutes:02d}:{remaining_seconds:02d}"
        return f"{remaining_minutes:02d}:{remaining_seconds:02d}"

    def _hover_changed(self, cell: CellCoord | None) -> None:
        if cell is None:
            self.statusBar().clearMessage()
            return
        self.statusBar().showMessage(f"Row {cell.row + 1}, column {cell.col + 1}")


def main() -> int:
    """Open the standalone whiteboard application."""
    application = QApplication.instance()
    owns_application = application is None
    if application is None:
        application = QApplication([])
    window = WhiteboardWindow()
    window.show()
    if not owns_application:
        return 0
    return cast(int, application.exec())


if __name__ == "__main__":
    raise SystemExit(main())
