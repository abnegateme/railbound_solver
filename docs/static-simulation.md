# Deterministic simulation (M6–M7)

M6 replays rails; M7 adds observed World 2–4 devices. The board is immutable;
`SimulationState` holds selected switch outputs and gate states. Coupling is
unsupported.

## Replay a placement

```python
from pathlib import Path

from railbound import load_level, load_placement, simulate

level = load_level(Path("data/example-level.json"))
placement = load_placement(Path("data/example-placement.json"))
result = simulate(level, placement)
assert result.succeeded
```

## Entry and movement convention

An actor enters its current cell through the port opposite its travel
direction, follows its internal transition, crosses the matching neighbour
port, and adopts the exit port as its next direction. An actor at `(0, 0)`
travelling `E`, for example, enters through `W`.

## API

```python
from railbound import SimulationOptions, simulate

result = simulate(level, placement, SimulationOptions(max_ticks=100))
assert result.succeeded
```

`simulate()` compiles the board and repeatedly calls `step()`. State, result,
and event objects are immutable. `max_ticks` turns a cycle into `step_limit`.

## Tick order and device timing

Every `step()` uses one immutable input state:

1. Derive a move intent for each active actor, sorted by actor ID, using gate
   and switch values from the beginning of the tick.
2. A switch connects its perpendicular `entry_port` bidirectionally with the
   selected main-line output. Entry from the other main-line port merges
   one-way into the selected output; the reverse transition is unavailable.
   A base placeable switch has no channel. A wagon first moves onto a
   tunnel mouth. On the following tick it crosses to the rail beside the
   paired mouth; that transfer takes one tick.
3. A closed gate holds the actor on its current cell for this tick and emits
   a `wait` event. If an intent cannot enter a track, reaches an unconnected
   port, or exits the board, finish atomically with the first actor-ID-ordered
   failure.
4. Detect simultaneous same-cell, head-on edge-swap, shared-tunnel, and
   collisions between moving and waiting actors. Sharing a target cell is a
   collision even when its static topology contains separate internal
   transitions. A collision is terminal
   and no button effects occur.
5. Apply every accepted move together. Each actor entering a button emits a
   press event; press events are sorted by actor ID, then button ID.
6. Each press toggles every same-channel gate and switch in global device-ID
   order. Multiple presses on a channel therefore toggle its targets once per
   press and can leave them unchanged after an even number of presses.
7. Mark matching arrival requirements as complete, then evaluate their
   optional relative order and emit success if all are met.

A button cannot open a gate for the same tick. A waiting actor can enter it
on the next tick after the button opens it. Buttons toggle; an unchannelled
switch stays at `initial_output`. Arrived actors no longer move or collide.
Rails hold no persistent occupancy state: actors may reuse the same transition
on later ticks, while simultaneous entry into one cell remains a collision.
Actor starts are fixed aligned straights and arrival cells are fixed oriented
terminals, so neither can be replaced by a switch. A transition must leave
through a different port from the one used to enter; an actor therefore cannot
reverse back into the cell it occupied on the previous tick.

## Events and failures

`SimulationResult.events` is deterministic: sequences start at zero and ticks
at one. Failures are:

- `derailment`: the actor cannot follow an internal transition from its entry
  port.
- `dead_end`: its selected exit has no matching in-bounds neighbour port.
- `boundary_exit`: its selected exit leaves the board.
- `collision`: simultaneous intents share a target cell, swap an edge, share
  a tunnel, or enter a waiting actor's cell.
- `arrival_order`: a newly completed arrival contradicts `arrival_order`.
- `step_limit`: the configured replay bound was exhausted.

Events also contain `phase`, `device_ids`, optional before/after values, and
causal IDs. Moves cause tunnel/button events; button events cause state
changes. Shared tunnels report `collision` and both endpoint IDs.
