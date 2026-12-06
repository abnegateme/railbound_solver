# Constructive graph solver

`solve()` constructs legal connected `RailPlacement` values and replays each
through the deterministic simulator. A placement is a solution only when that
replay finishes with `SimulationStatus.SUCCESS`. The default API call returns
the first solution after removing every individually redundant rail it can
find. `SolverOptions(retain_unoptimized_solution=True)` also retains the
simulator-verified placement before removal, followed by its reduced version
when different. `find_all=True` continues through all candidates produced by
the selected search policy and remains available for diagnostics.

```python
from pathlib import Path

from railbound import SolverLimits, load_level, solve

level = load_level(Path("data/example-level.json"))
result = solve(level, SolverLimits(max_placements=1_000, max_ticks=100))
assert result.solved
assert result.placement is not None
assert result.simulation is not None
```

## Command-line use

Use the stage command with an authoritative, manually authored `level.json`:

```bash
python3 -m railbound solve \
  --level data/example-level.json \
  --placement-output data/solved-placement.json \
  --max-placements 10000
```

It writes a portable placement only after replay reaches success. Exit status
`2` means that the search exhausted a requested bound or the level has no
valid placement in its inventory; no output placement is written in either
case. `--max-rails` and `--max-ticks` expose the other `SolverLimits` bounds.

## Primary interactive workflow

The Windows-host `interactive` command opens the one primary session, rather
than a separate solver window. The visual **Cells** workspace continues from
the calibrated screenshot and in-memory crops. Once every cell is reviewed,
**Formalize level** compiles the annotations into the validated in-memory
`Level` after asking for the level's available rail count. **Solve level**
remains on the same **Workflow** tab and constructs a connected solution within
that gameplay budget unless the user presses **Stop**.
Formalization opens the schematic **Level / solutions** workspace. Only
simulator-verified solutions are visualized there, as soon as they are found;
arrow buttons move through every solution retained so far. Statistics are
appended to the activity log. The optional
**Placement** tab can load or paste a manual `placement.json`, inspect its M5
port graph, and replay it through M6–M7.

Each item in `result.solutions` includes its placement, `SimulationResult`,
event trace, and the candidate number at which it was found. Legacy
`placement`, `simulation`, and `trace` fields retain the first solution. A
stopped search has status `stopped` and keeps all solutions found
before the request. When no placement can be found, the solution fields are
empty and status is `unsolvable`.
One placement is shared by every actor, so replay accepts sequential rail reuse.
Simultaneous same-cell and head-on conflicts remain collisions regardless of
the cell's internal topology. Optional `arrival_order` is part of the
authoritative replay state and therefore filters solver results.
Actor starts and arrival targets are fixed oriented topology rather than
placement cells: starts use an aligned straight and targets use a one-port
terminal. They may be visited again on a later tick. Candidate generation
uses only `buildable_cells`, so obstacles cannot receive rails or participate
in a route. It also rejects every rail orientation with a port facing outside
the grid or into an obstacle.
The rear port beneath an actor already standing at the edge is only a virtual
initial entry and is exempt; the actor's first movement must point in bounds.
Route history is tracked by cell, entry port, required station visits, and
button-toggle parity. The fixed rail under a wagon belongs to the topology
layer while the wagon occupies the dynamic simulation layer, so another
wagon—or the same wagon after a loop—may traverse that rail after it has been
vacated. Returning to the same entry after visiting a station or pressing a
button remains available; repeating an unchanged route state is pruned.
Interactive formalization exposes the observed straight, curved, and
three-port switch rails. A switch candidate has one perpendicular branch and
two mutually opposite main-line ports. The branch connects bidirectionally to
the selected port, while the other port merges one-way into it. The generic
topology model retains four-way crossings for future explicit level
inventories, not as an implicit interactive default.

The constructive search grows one component backward from the arrival goal.
At every step it may add a rail only at an unoccupied buildable frontier cell
that directly extends topology already connected to that goal. It never builds
separate wagon components for later merging. Partial placements reached
through different construction orders share one canonical signature.
As soon as every required actor-to-goal route exists, the candidate is replayed
without padding it to an exact rail-count layer. After a successful replay,
rails are removed one at a time and a removal is retained only when the smaller
placement still succeeds. When the first verified layout uses less than
the budget, the solver also replays a connected full-budget extension before
retaining it. The whiteboard keeps the full and reduced verified placements
for selection with its solution controls.
Automatic search starts with a weighted route graph. Levels with stations,
buttons, or gates give this phase 100,000 route states by default, then
continue with joint search over one placement and the exact simulation state
of every wagon.
For initially closed gates, automatic search first reserves up to half of its
route budget (at most 50,000 states) for routes where the first planned wagon
visits a matching button. Other routes remain available afterward. Button
route states include toggle parity, allowing a wagon to revisit a rail after
changing a switch. Required button visits do not add station waiting ticks.
Levels without these elements retain the route planner as their fast path.
The route phase plans the declared arrival order first, then other
wagon construction orders to expose different merge points. A buildable cell
carries a construction cost on first use and no additional construction cost
when a later wagon reuses it. Concrete rail shapes are assigned only after one
complete goal-to-all-wagons network has been planned. Junctions requiring four
ports are rejected during routing rather than expanded as placement candidates.
Every partial cell signature must already match at least one available straight,
curve, switch, or crossing orientation. If adding a wagon would require an
impossible set of directed transitions, the graph search tries the next
weighted route and can backtrack to an earlier wagon instead of discarding one
finished graph and stopping.
The selected piece must expose exactly the ports used by the finished network.
A two-port route cell therefore receives a straight or curve, not a switch with
an unused branch into an empty neighbour. A switch is considered only after a
third routed edge actually reaches that cell.
The connectivity index preserves the switch's directed merge semantics: the
branch and selected output connect both ways, while the other main-line side
only merges toward the selected output. This is the same rule used at runtime.
Movement edges also carry an arrival-priority weight derived from
`arrival_order`: earlier wagons pay a larger per-step cost and therefore prefer
shorter paths, while later wagons are biased toward reusing the common network.
Without gates, a planned route has a predictable arrival tick even when
buttons toggle switches. The exit of a switch is fixed when a wagon enters it,
even if a button toggles that switch in the same tick. The first visit to each
numbered station adds two waiting ticks. Consecutive wagons sharing a goal are
planned for later arrival ticks, and moves or waits that would collide with
previously planned wagons are rejected while a route grows.
Replay still decides whether the actual switch states permit that route. Gate
delays remain simulator-authoritative. Before a wagon reaches any gate, route
planning rejects collisions on cells and on tunnel-exit edges. After a gate,
the exact replay checks timing. Before routing, cells must be reachable
from a required wagon and able to reach that wagon's oriented goal. A second,
node-weighted Steiner bound asks
whether a connected graph containing the candidate cell, every wagon start,
and the shared goal can still fit the available rail budget. Cells failing
either test are never presented to the route planner. Unassigned cells and
button-controlled switches are treated permissively. Fixed switches use their
selected output; blocked cells, manual exclusions, oriented goal entries, and
tunnel links remain authoritative.
This restriction preserves every minimum solution: each rail used by a replay
is reachable from a start before its first traversal, while a disconnected
unused rail can be removed to produce a smaller equivalent placement.

The recursive connected-graph search is retained only as an explicit
`SolverOptions(constructive_fallback=True)` diagnostic fallback; it is disabled
by default so failure of the weighted planner cannot silently turn into a
multi-million-state placement enumeration. For station levels, the planner
tracks visited platforms and computes an optimistic shortest remaining route
through all unvisited platforms to the oriented goal. A best-first queue is
capped at 50,000 partial routes; if it fills, complete iterative deepening
continues the search without an unbounded frontier. Up to eight distinct
platform cells receive an exact subset bound on the optimistic port graph when
that graph fits a fixed size cap. Larger cases use a goal-distance bound to
keep preprocessing bounded.
The rail budget also reserves room for unvisited buildable platforms.
The whiteboard passes `continue_planning` to `solve()`: after every 50,000
route-state expansions the worker waits for **Continue search**, then resumes
the current search. Iterative deepening may revisit prefixes, so the state
count includes those expansions. The planner rejects a partial route as soon
as its distinct rail cells exceed the budget. It counts the move onto a tunnel
mouth separately from the next tick's transfer. Waiting time is excluded from
reported search time.
Joint search chooses a rail only when a wagon is about to enter an empty
buildable cell. It advances every wagon through the same simulator step, so
button presses, switch selection, gate waits, station stops, collisions, and
arrival order share one state. Its transposition cache holds up to 20,000
states by default. A separate set tracks states on the current search path,
so a cycle is rejected even after its cache entry is evicted. Joint search
extends only the board data read by simulation when adding a rail; complete
candidates are compiled and replayed before retention. Added full-budget rails
must connect through matching ports to the wagon network, including tunnel
links. When enough legal cells are available, a successful joint path
emits a full-budget layout before its used-rail layout, so the whiteboard can
retain both the original and a reduced solution. The
public SolverOptions search_mode selects auto, routes, or joint for diagnostics.
route_state_budget limits the automatic route phase, while joint_cache_size
sets the joint cache capacity. SolverLimits.max_ticks bounds every replay and
joint path. The whiteboard uses auto mode and keeps its pause and stop controls
during both phases.

The interactive session additionally uses forced buildable cells, optimistic
port-connectivity pruning, canonical rail rotations, deterministic heuristic
ordering, and a per-placement runtime-state cache. These optimizations can
only discard candidates that cannot succeed; every reported solution is still
replayed by the simulator. The GUI reports replay, pruning, cache, and
elapsed-time totals in the activity log.

## Current construction rules

- The finite grid is a hard boundary; no rail port may point outside it.
- A buildable cell holds at most one placed rail.
- Rails connect only through matching north, east, south, and west ports of
  adjacent cells.
- Actors must reach their assigned goal cells in the declared arrival order.
- Observed fixed rails cannot be changed. New rails may join only their
  existing exposed ports.
- Fixed two-port rails declare any two distinct sides. Fixed three-port rails
  declare a perpendicular side branch and selected longitudinal output; the
  opposite longitudinal side is inferred.
- Actor starts use fixed aligned straight track; goal cells use fixed oriented
  terminal track.
- A three-port switch has two longitudinal ports and one perpendicular branch.
  The branch and one selected longitudinal port form the selected route; the
  other longitudinal port merges toward that output.
- Obstacles are not buildable and no placed rail may expose a port toward one.

## Deterministic candidate order

The generator grows one connected graph backward from goal frontiers up to
the level inventory. For actors that share a goal, a minimum optimistic common
network supplies a safe lower bound; fixed topology and tunnel links do not
consume rails. At each recursive state it orders reachable frontier cells by
`(row, col)`, piece kinds as `straight`,
`curve`, `switch`, `crossing`, and orientations clockwise. Equivalent
rotations are omitted: straights use `N` and `E`; switches use four branch
directions and two opposite selections; crossings use `N`. Per-cell variants
that point beyond the grid or into an obstacle are omitted. Search order is
stable between runs.

The interactive workflow does not set the search-only `max_placements` or
`max_rails` overrides; the level's rail inventory still limits every legal
placement as part of the game rules. These overrides remain available to
bounded API and CLI callers, while `max_ticks` bounds each replay. The GUI can
show the current candidate number, but not a precomputed exact total: obtaining
the total with recursive connectivity pruning would require performing the
same traversal a second time. For measurements or regressions,
`SolverOptions.baseline()` disables optional pruning, heuristic ordering, and
runtime caching while retaining constructive frontier generation. Custom
conservative predicates can be supplied through
`SolverOptions.pruning_predicates`.

`benchmark_search(level, limits)` runs the baseline and optimized policies
under identical bounds and returns both results plus replay/state reductions.
Use explicit small limits when benchmarking a large unsolved level.
