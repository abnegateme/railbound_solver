# Static board topology (M5)

M5 compiles a validated `Level` and a separate `RailPlacement` into a
deterministic port graph. It does not move actors or mutate device state. The
compiled board retains immutable switch, button, gate, and tunnel definitions
for M7 simulation. Tunnel mouths and their remote edges also appear in the
static graph.

## Compile a placement

```python
from pathlib import Path

from railbound import compile_board, load_level, load_placement

level = load_level(Path("data/example-level.json"))
placement = load_placement(Path("data/example-placement.json"))
board = compile_board(level, placement)
```

## Placement document

`RailPlacement` is a versioned JSON document that names the level it belongs
to and lists zero or more rails:

```json
{
  "schema_version": 1,
  "level_id": "example-straight-arrival",
  "rails": [
    {
      "cell": {"row": 0, "col": 1},
      "piece_kind": "straight",
      "orientation": "E"
    }
  ]
}
```

Use `load_placement(path)` and `save_placement(placement, path)` to read and
write the document. A placement may be empty, but it cannot list the same cell
twice. Its `level_id` must match the `Level.id` passed to
`validate_placement(level, placement)` or `compile_board(level, placement)`.

Each rail must be on one of the level's `buildable_cells`, so the board itself
always provides the finite upper bound of one rail per buildable cell. The
level's `total_budget`, when present, adds an explicit upper limit. A non-empty
`piece_counts` list both limits the named kinds and excludes unnamed kinds from
the placement.
A placement is invalid when any of its ports faces beyond the finite grid.
Cells omitted from `buildable_cells`, including obstacles, cannot receive a
rail; without separate fixed topology they are absent from the compiled port
graph and cannot be crossed by a route. A placed rail is also invalid when one
of its ports points into such a blocked cell or into a side that an adjacent
fixed track does not expose.

## Static rail definitions

The supported `piece_kind` values are `straight`, `curve`, `switch`, and
`crossing`. `orientation` is one of `N`, `E`, `S`, or `W`; it rotates the
canonical north-facing definition clockwise. For a switch, `orientation`
instead names its perpendicular branch and the required `switch_output`
selects one of the two mutually opposite main-line ports.

| Kind | Canonical internal transitions |
| --- | --- |
| `straight` | `N` ↔ `S` |
| `curve` | `N` ↔ `E` |
| `switch` | asymmetric three-port routing described below |
| `crossing` | `N` ↔ `S` and independently `E` ↔ `W` |

For example, an east-oriented straight has the `E` ↔ `W` transition. Rotation
is retained exactly as authored even when it produces an equivalent topology,
such as `N` and `S` straights; solver canonicalisation is a later concern.
`rail_piece_transitions(kind, orientation, switch_output)` exposes the
definitions directly; `switch_output` is omitted for other piece kinds.

A placeable switch has eight canonical variants: four perpendicular branch
directions times two opposite main-line selections. If `X` is selected and
`Y` is the other main-line port, routing is `branch ↔ X` plus the one-way
merge `Y → X`; `X → Y` is unavailable. The selected state is fixed when a
base rail is placed. It is therefore runtime routing, not an undirected static
transition. The compiled piece exposes its three ports while the corresponding
immutable `Switch` definition supplies movement semantics.

## Compiled graph

Every used cell edge is a `PortNode(cell, port)`. The compiler adds three
separate kinds of undirected `PortConnection`:

- `internal` joins the two ports paired by one static non-switch rail inside
  its cell.
- `adjacent` joins facing ports of rails in neighbouring cells only when both
  ports exist. A one-port fixed terminal can accept entry but has no internal
  transition.
- `tunnel` joins paired tunnel mouth ports across the board. A one-sided mouth
  uses the same port for entering and exiting; the simulator traverses the
  remote link and exits the paired mouth within one movement tick.

Consequently geometric neighbours are not automatically connected. A rail
facing a neighbour with no matching port remains in `unconnected_ports`.
Validated levels and placements cannot face beyond the level dimensions, so
`boundary_exits` normally remains empty. It may contain the virtual rear port
of a fixed actor start at the board edge; that port represents the actor's
initial orientation rather than buildable track outside the grid.
`connected_components` is a deterministic tuple of port-node components for
inspection. A crossing contains two independent internal components unless
other rails join them outside that cell.

`CompiledBoard.transition(port)` traverses a static rail within one cell and
`CompiledBoard.adjacent(port)` traverses one validated cell boundary. Both
return `None` when the requested edge does not exist. Tunnel edges appear in
`CompiledBoard.tunnel_connections` and `connections_for(port)`. Switch and
tunnel traversal are resolved by the simulator from their definitions.
