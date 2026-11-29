# Whiteboard

The whiteboard is a standalone native editor for composing a level directly
from semantic primitives. Install the GUI extra, then launch it without
arguments:

```powershell
.\.venv-gui\Scripts\railbound-whiteboard.exe
```

The editor provides a resizable sketch-style grid and a primitive palette:

- obstacles mark blocked cells;
- excluded cells remain visually empty but are removed from placement search;
- empty rails let two or three of the four directions be toggled on;
- three-way junction rails expose their primary connection;
- goal rails have an editable entry direction;
- wagon rails have an editable travel direction and wagon number.

Choose a primitive and left-click an empty cell to place it. Left-click an
existing primitive to select and edit it in the inspector. Right-click removes
the primitive. Rows and columns may be changed immediately while the board is
empty. Once primitives are introduced, the grid may only shrink as far as its
last occupied row and column, so resizing never discards level objects.

The draft stores editable semantic primitives rather than pixels or recognition
results. **Save drawing** writes that draft to a versioned JSON document, and
**Load drawing** restores it without rebuilding the mission by hand. The rail
budget is part of the saved drawing. **New** resets the editor to its initial
empty grid, default rail budget, rail tool, and unsaved state.

**Solve** validates and formalizes the drawing, then searches every placement
allowed by the current rail inventory and simulator rules. The search runs in
the background and can be stopped while retaining solutions already found.
An indeterminate activity bar reports elapsed time, explored search states,
complete candidates, and the current rail-count layer; an exact percentage is
not available without first performing the same recursive search.
Every verified solution is available through the previous/next controls and is
drawn over the same board after the search completes or is stopped. Drawing and
hover highlighting are locked during search and solution review; choose
**Edit level** to clear the solution overlay and resume editing.
Placeable rails remain limited to straight, curved, and three-way switch pieces.
The data model reserves four-way topology for possible later levels, but the
current editor does not allow a fourth side to be selected.

Before generating placements, the solver also removes buildable cells without
an optimistic port-level route to an arrival. Obstacles, manually excluded
cells, fixed topology, the arrival's usable entry side, and tunnel links
participate in that check. This safely skips isolated board regions that cannot
contribute to any route.

The current standalone ruleset expects one goal rail. Multiple uniquely
numbered wagons share that goal and must arrive in wagon-number order. The
versioned drawing format is intentionally separate from `level.json`, so new
whiteboard primitives and future level mechanics can be added without treating
an editable sketch as an authoritative solver level.
