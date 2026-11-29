# Whiteboard

The whiteboard is a standalone native editor for composing a level directly
from semantic primitives. Install the GUI extra, then launch it without
arguments:

```powershell
.\.venv-gui\Scripts\railbound-whiteboard.exe
```

The editor provides a resizable sketch-style grid and a primitive palette:

- obstacles mark blocked cells;
- empty rails let two or three of the four directions be toggled on;
- triple rails also expose their currently active connection;
- goal rails have an editable entry direction;
- wagon rails have an editable travel direction and wagon number.

Choose a primitive and left-click an empty cell to place it. Left-click an
existing primitive to select and edit it in the inspector. Right-click removes
the primitive. Rows and columns may be changed immediately while the board is
empty. Once primitives are introduced, the grid may only shrink as far as its
last occupied row and column, so resizing never discards level objects.

The draft stores editable semantic primitives rather than pixels or recognition
results. The **Solve** button is currently a placeholder. Level formalization,
solver integration, and interactive solution playback will be added on top of
this editor boundary.
