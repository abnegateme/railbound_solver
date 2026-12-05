# Semantic level schema (M4)

`level.json` is the authoritative, image-independent input to future board
compilation, simulation, and solving. Recognition output, crop provenance,
and M8 `LevelDraft` labels must stay in a separate report; a level contains no
filenames, pixels, or confidence scores.

The current schema is version `1` and accepts only the ruleset
`railbound-observed-v1`. Unknown fields and unknown schema versions are
rejected, so a reader cannot silently reinterpret a newer document.

See [`data/example-level.json`](../data/example-level.json) for a complete,
small manually authored document.

## Use

Create and validate a semantic level without a screenshot, then persist it
with the public functions:

```python
from pathlib import Path

from railbound import load_level, save_level

level = load_level(Path("data/example-level.json"))
save_level(level, Path("output/level.json"))
```

## Top-level fields

| Field | Meaning |
| --- | --- |
| `schema_version` | Format version. Must be `1`. |
| `ruleset_version` | Observed game-rule vocabulary. Must be `railbound-observed-v1`. |
| `id` | Stable document identifier, using letters, digits, `.`, `_`, `:`, or `-`. |
| `rows`, `cols` | Positive board dimensions. All coordinates are zero-based `(row, col)`. |
| `metadata` | Optional human-readable `title`, `world`, and `source`. |
| `terrain` | Optional descriptive terrain labels; these do not imply simulator behavior yet. |
| `buildable_cells` | The complete set of cells in which a future `RailPlacement` may propose a rail. Obstacles are excluded. |
| `fixed_tracks` | Immutable track pieces, specified by ports and internal transitions; one-port pieces are terminals. |
| `actors` | Required initial actors, with position, travel direction, type, and optional number/color. |
| `switches`, `buttons`, `gates`, `stations`, `tunnel_endpoints` | Optional device layers with runtime behavior. |
| `rail_inventory` | A non-negative `total_budget`, per-`piece_kind` counts, or both. |
| `win_condition` | Required arrivals, their optional actor-ID ordering, and/or required actor couplings. |

`CellCoord` is shared with grid calibration but has a different role here: it
is a semantic cell, not an image measurement. Coordinates must be in bounds
wherever they appear.

Only cells listed in `buildable_cells` may receive a placed rail. An obstacle
annotation contributes terrain evidence but no buildable cell or fixed track,
so it cannot participate in a route. Neither fixed nor placed neighbouring
topology may expose a port towards such a cell. This rule is based on formal
cell capabilities rather than a particular terrain label, allowing future
obstacle types to remain blocked without solver-specific cases.

## Track topology

Ports are the cell-edge strings `N`, `E`, `S`, and `W`. A `fixed_tracks` item
lists each used port exactly once and contains transitions that pair those
ports. A straight or curve has one pair; a crossing has two independent pairs.
That independence is topological only: simultaneous actors still collide in
one cell. The same rail may be reused by another actor on a later tick.
The validator rejects duplicated ports, ports missing from transitions, and
transitions that mention undeclared ports. `fixed_tracks` must have `fixed` set
to `true`. Placeable rails live in the separate M5 `RailPlacement` document,
which can be paired with this level without changing its authoritative
fixed-object data. See [`board-topology.md`](board-topology.md).

Every actor cell contains a fixed straight aligned with the actor direction.
Every arrival target contains a fixed one-port terminal matching its required
`entry_port`. Neither kind of cell is buildable or may contain a switch, but
its fixed topology may be entered again on a later tick. Ports on fixed tracks,
switches, tunnels, and arrival requirements must face an in-bounds rail-capable
cell. The rear port beneath a starting actor is a virtual origin for a car
already standing on that rail; it may face an obstacle or the board edge. The
actor's forward direction must still lead to an in-bounds rail-capable cell.
In interactive annotation the goal field stores the wagon's arrival direction;
formalization converts it to the opposite cell-edge `entry_port`.

## Cross-object validation

The loader rejects duplicate entity IDs across tracks, actors, and devices;
duplicate cells within a single layer; fixed tracks on buildable cells;
out-of-bounds coordinates; unknown actor IDs in a win condition; and tunnel
pair IDs that do not have exactly two endpoints in distinct cells. Tunnel
mouths occupy their cells and cannot overlap buildable cells, fixed tracks,
actors, or other devices. Equal `entry_port` and `exit_port` describe a
one-sided mouth that connects to the paired exit in both directions. A switch
has one entry and two distinct outputs, and its initial output must be one of
them. A switch may declare a button `channel`; it is otherwise fixed at its
initial output. Buttons use the observed `toggle` activation behavior, and
every button channel must control at least one same-channel gate or switch.
Placeable base switches use the same asymmetric routing model without a
channel. The perpendicular branch and selected main-line port connect in both
directions; the other main-line port merges one-way into the selected port.
The reverse transition from the selected port to the other main-line port is
not available.

Stations occupy blocked cells, carry a wagon number, and point to an
adjacent rail-capable cell. The number must identify exactly one actor. That
wagon must visit the indicated rail before reaching its goal. It pauses for
two full ticks after entry, then continues. A wagon already on the indicated
rail at tick zero counts as a visit and waits during its first two ticks.

At runtime, entering a button toggles every same-channel gate and switch after
the tick's movements resolve. A closed gate holds a wagon on the preceding rail until it opens. Entering
a tunnel endpoint through its `entry_port` transfers the actor through its
pair and out of the paired endpoint's `exit_port` in that same tick. Full
precedence and event-trace semantics are documented in
[`static-simulation.md`](static-simulation.md).

Use `load_level(path)` to parse and validate an existing document and
`save_level(level, path)` to write readable JSON. Both are available from
`railbound.level_io` and the package root.
