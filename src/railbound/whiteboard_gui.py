"""Native sketch-style editor shell for composing Railbound levels."""

from __future__ import annotations

from itertools import combinations
from math import sin
from typing import cast

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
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
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from railbound.geometry import CellCoord
from railbound.level import Port
from railbound.whiteboard import (
    BoardDraft,
    BoardItem,
    GoalRailTile,
    ObstacleTile,
    PrimitiveKind,
    RailTile,
    WagonRailTile,
)

_MAX_GRID_SIZE = 64
_BOARD_INSET = 48.0
_CHALK = QColor("#d9e4d9")
_CHALK_MUTED = QColor("#91a79b")
_ACCENT = QColor("#efb84a")
_PORT_ORDER = (Port.NORTH, Port.EAST, Port.SOUTH, Port.WEST)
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


class SketchBoard(QWidget):
    """Responsive chalkboard canvas with deterministic hand-drawn grid lines."""

    hovered_cell_changed = Signal(object)
    cell_clicked = Signal(object)
    cell_erase_requested = Signal(object)

    def __init__(self, board: BoardDraft, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._board = board
        self._hovered_cell: CellCoord | None = None
        self._selected_cell: CellCoord | None = None
        self._grid_rect = QRectF()
        self.setMouseTracking(True)
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        return QSize(900, 660)

    def board_resized(self) -> None:
        """Refresh the geometry after the draft dimensions change."""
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
        self._paint_selection(painter)
        self._paint_labels(painter)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        cell = self._cell_at(event.position())
        if cell == self._hovered_cell:
            return
        self._hovered_cell = cell
        self.hovered_cell_changed.emit(cell)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        cell = self._cell_at(event.position())
        if cell is None:
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.cell_erase_requested.emit(cell)
        elif event.button() == Qt.MouseButton.LeftButton:
            self.cell_clicked.emit(cell)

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
        if self._hovered_cell is None:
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
            elif isinstance(item, RailTile):
                self._paint_rail(painter, area, item)
            elif isinstance(item, GoalRailTile):
                self._paint_goal(painter, area, item)
            elif isinstance(item, WagonRailTile):
                self._paint_wagon(painter, area, item)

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

    def _paint_rail(self, painter: QPainter, area: QRectF, rail: RailTile) -> None:
        painter.save()
        active = frozenset(rail.connection)
        for port in rail.ports:
            color = QColor(_CHALK if len(rail.ports) == 2 or port in active else _CHALK_MUTED)
            color.setAlpha(230 if port in active else 125)
            self._draw_rail_arm(painter, area, port, color)
        center = area.center()
        painter.setBrush(QColor("#1b332a"))
        painter.setPen(QPen(_ACCENT if len(rail.ports) == 3 else _CHALK, 2.0))
        painter.drawEllipse(center, 4.0, 4.0)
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

        solve = QPushButton("Solve")
        solve.setObjectName("calculateButton")
        solve.setToolTip("Solver integration will be added in the next step")
        solve.clicked.connect(self._show_solver_placeholder)
        layout.addWidget(solve)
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

        hint = QLabel("Left click to place or select  ·  Right click to erase")
        hint.setObjectName("hint")
        hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        hint.setParent(self._canvas)
        hint.adjustSize()
        hint.move(18, 18)
        self._hint = hint
        center_layout.addWidget(canvas_frame, stretch=1)
        layout.addWidget(center, stretch=1)
        layout.addWidget(self._build_inspector())

        self._rows_input.valueChanged.connect(self._resize_board)
        self._cols_input.valueChanged.connect(self._resize_board)
        self._canvas.hovered_cell_changed.connect(self._hover_changed)
        self._canvas.cell_clicked.connect(self._cell_clicked)
        self._canvas.cell_erase_requested.connect(self._erase_cell)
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
            (PrimitiveKind.RAIL.value, "═  Empty rail"),
            (PrimitiveKind.GOAL.value, "◎  Goal rail"),
            (PrimitiveKind.WAGON.value, "▣  Wagon rail"),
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
        rail_layout.addWidget(self._label("OPEN DIRECTIONS · SELECT 2 OR 3"))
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

    def _sync_controls(self) -> None:
        self._rows_input.blockSignals(True)
        self._cols_input.blockSignals(True)
        self._rows_input.setMinimum(self._board.minimum_rows)
        self._cols_input.setMinimum(self._board.minimum_cols)
        self._rows_input.setValue(self._board.rows)
        self._cols_input.setValue(self._board.cols)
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
        if self._board.item_at(cell) is not None:
            self._select_cell(cell)
            return
        if self._active_tool is PrimitiveKind.OBSTACLE:
            item = ObstacleTile()
        elif self._active_tool is PrimitiveKind.RAIL:
            item = RailTile()
        elif self._active_tool is PrimitiveKind.GOAL:
            item = GoalRailTile()
        elif self._active_tool is PrimitiveKind.WAGON:
            item = WagonRailTile()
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
            self._rail_editor.setVisible(isinstance(item, RailTile))
            self._goal_editor.setVisible(isinstance(item, GoalRailTile))
            self._wagon_editor.setVisible(isinstance(item, WagonRailTile))
            if self._selected_cell is None:
                self._selection_label.setText("Nothing selected")
            else:
                self._selection_label.setText(
                    f"Row {self._selected_cell.row + 1}, column {self._selected_cell.col + 1}"
                )

            if isinstance(item, RailTile):
                self._inspector_note.setText(
                    "Enable two or three exits. A triple also has an active route."
                )
                for port, button in self._port_buttons.items():
                    button.setChecked(port in item.ports)
                self._refresh_connection_options(item.ports, item.connection)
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
            elif isinstance(item, ObstacleTile):
                self._inspector_note.setText("Obstacle · this cell is blocked.")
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
        if not isinstance(item, RailTile):
            return
        selected = [port for port in _PORT_ORDER if self._port_buttons[port].isChecked()]
        if len(selected) > 3 or len(selected) < 2:
            self._port_buttons[changed_port].setChecked(not checked)
            return
        connection = item.connection
        if any(port not in selected for port in connection):
            connection = cast(tuple[Port, Port], tuple(selected[:2]))
        self._replace_selected(RailTile(tuple(selected), connection))

    def _refresh_connection_options(
        self, ports: tuple[Port, ...], connection: tuple[Port, Port]
    ) -> None:
        self._rail_connection.blockSignals(True)
        self._rail_connection.clear()
        selected_index = 0
        for first, second in combinations(ports, 2):
            label = f"{first.value} ↔ {second.value}"
            value = f"{first.value}:{second.value}"
            self._rail_connection.addItem(label, value)
            if frozenset((first, second)) == frozenset(connection):
                selected_index = self._rail_connection.count() - 1
        self._rail_connection.setCurrentIndex(selected_index)
        self._rail_connection.blockSignals(False)
        is_triple = len(ports) == 3
        self._connection_label.setVisible(is_triple)
        self._rail_connection.setVisible(is_triple)

    def _rail_connection_changed(self) -> None:
        if self._updating_inspector or self._rail_connection.currentData() is None:
            return
        item = self._selected_item()
        if not isinstance(item, RailTile):
            return
        first, second = str(self._rail_connection.currentData()).split(":")
        self._replace_selected(RailTile(item.ports, (Port(first), Port(second))))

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

    def _replace_selected(self, item: BoardItem) -> None:
        if self._selected_cell is None:
            return
        self._board.place(self._selected_cell, item)
        self._board_changed()

    def _show_solver_placeholder(self) -> None:
        self.statusBar().showMessage(
            "Solver integration is the next step; the board draft is ready for it.", 5000
        )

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
