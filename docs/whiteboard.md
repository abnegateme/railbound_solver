# Whiteboard

The whiteboard is a standalone native editor for composing a level directly
from semantic primitives. Install the GUI extra, then launch it without
arguments:

```powershell
.\.venv-gui\Scripts\railbound-whiteboard.exe
```

The editor provides a resizable sketch-style grid and a primitive palette:

- obstacles mark blocked cells;
- passenger stations are blocked cells with a wagon number and an arrow toward
  a neighbouring rail; that wagon must visit the indicated rail and waits there
  for two ticks before moving on;
- excluded cells remain visually empty but are removed from placement search;
- empty rails let two or three of the four directions be toggled on;
- button rails have two or three directions and toggle every gate or channel
  switch on their lettered channel when a wagon enters;
- channel switches have three directions, an initial route, and a lettered
  channel; a matching button changes their route for the next tick;
- gate rails have two track sides, a channel, and an editable initial open or closed state;
- three-way junction rails expose their primary connection;
- goal rails have an editable entry direction;
- wagon rails have an editable travel direction and wagon number;
- tunnel exits have a pair letter and a track side facing an adjacent rail.

Two tunnel exits with the same letter connect their adjacent rails across the
board. A wagon first moves onto the entrance mouth. On the next tick it
crosses the tunnel and appears beside the paired mouth; the transfer itself
takes one tick. A wagon travelling out of the paired mouth collides with one
entering that mouth head-on in the same tick.
The editor assigns the next matching letter automatically; the inspector can
change the letter or track side. Solve requires exactly two exits per letter.

A closed gate holds a wagon on the previous rail. A button pressed during a
tick changes gate and channel-switch states for the next tick. A wagon already
entering a switch keeps the exit selected before that button press. The
inspector lets you set two or three directions and the active junction
connection for a button rail. Gates have two track sides. The channel switch
uses three track sides and a selected initial route. All three devices use a
channel from A to Z. At least one gate or channel switch must share every
button channel before solving. The station inspector selects its wagon number
and arrow direction. The number must match a
wagon, and the arrow must point inside the board toward a rail-capable cell.
A route reaching the goal without visiting each station assigned to its wagon
fails.

Choose a primitive and left-click an empty cell to place it. Left-click an
existing primitive to select and edit it in the inspector. Hold the left mouse
button and drag around a cell to rotate a rail, button, gate, channel switch,
station, goal, wagon, or tunnel in 90° steps; this also works immediately after
placing one. The rail's shape and primary connection rotate together, while
wagon and station numbers and tunnel pair letters stay the same. Right-click
removes the primitive. Rows and columns may be changed immediately while the
board is empty. Once primitives are
introduced, the grid may only shrink as far as its
last occupied row and column, so resizing never discards level objects.

The draft stores editable semantic primitives rather than pixels or recognition
results. **Save drawing** writes that draft to a versioned JSON document, and
**Load drawing** restores it without rebuilding the mission by hand. The rail
budget is part of the saved drawing. **New** resets the editor to its initial
empty grid, default rail budget, rail tool, and unsaved state.

**Solve** validates and formalizes the drawing, then constructs a connected
placement allowed by the current rail inventory and simulator rules. The
search runs in the background and can be stopped while retaining a solution
already found. With **Auto continue** off, the fast planner pauses after
each batch of 50,000 explored route states. **Continue search** explores
another batch without restarting. With **Auto continue** on, the planner
crosses batch boundaries without waiting. **Pause** requests a stop at the
next batch boundary; **Continue search** resumes it with the current
auto-continue setting. **Stop search** works both while running and while
paused. The pause shows the cumulative state count. Routes exceeding the
available rail count are rejected before a complete network is assembled. If
even the lower bound exceeds the budget, the editor reports the minimum before
starting search.
An indeterminate activity bar reports elapsed time, explored search states,
complete candidates, and the size of the partial graph currently being
constructed; an exact percentage is not available without first performing
the same recursive search.
The displayed partial-graph size is construction depth, not a candidate sent
to replay. A connected candidate is counted only after every wagon has a route
to its required goal in that same placement.
Internal partial graphs are reported only as counters. Only simulator-verified
solutions are drawn on the board. Rejected replay candidates are counted in
search progress but never shown as solutions. Progress updates are sampled at
a cadence based on candidate speed, capped at 60 updates per second.
Verified solutions appear as they are found. The placement before rail removal
remains available alongside the reduced placement; use the previous/next
controls to switch between them. Each caption retains the time at which that
solution was found. Drawing and hover highlighting are locked during search
and solution review; choose
**Edit level** to clear the solution overlay and resume editing.
Placeable rails remain limited to straight, curved, and three-way switch pieces.
The data model reserves four-way topology for possible later levels, but the
current editor does not allow a fourth side to be selected.

Before generating placements, the solver removes a buildable cell unless it is
both reachable from a required wagon and able to reach that wagon's oriented
goal. It then checks a shared-network lower bound: connecting that cell, every
wagon, and the goal must fit the available rail count. Obstacles, manually
excluded cells, fixed topology, the goal's usable entry side, and tunnel links
participate in these checks. Thus long empty detours that cannot belong to any
budget-valid solution (including those on 1-11A) never enter route search.

The solver grows one connected graph backward from the goal and replays a
candidate as soon as that component reaches every wagon. Every intermediate
placement therefore remains connected to the goal. Once replay succeeds, it
retains the original placement and tries to remove rails one by one; a removal
is kept only when the smaller placement also succeeds. The final reduced
placement is retained separately when it differs. An optimistic common-network
bound still rejects branches that cannot connect all wagons sharing a goal
within the budget.
The fast path first treats wagons and the goal as known graph terminals. New
cells carry a construction cost, reused cells do not, and only after a complete
shared network is selected does the solver assign concrete rail shapes.
Rail-shape compatibility is nevertheless enforced while the graph is grown:
an edge may be added only while every affected cell can still be represented
by an available straight, curve, or switch. An incompatible cheapest path makes
the planner try the next path and, when needed, backtrack to an earlier wagon.
The preliminary connectivity check uses the same directed switch transitions
as simulation, so a valid merge or branch is not discarded before replay.
Concrete pieces expose exactly the ports used by the complete network. Thus a
two-port cell cannot generate switch variants with a dangling arm; it becomes a
switch only when a routed third edge is present.
The wagon-number order is planned first and supplies an additional per-step
weight: wagon 1 is biased toward the shortest arrival, and every later wagon is
routed with a greater estimated travel length while still preferring the
already built shared network. With stations, the planner tracks which
platforms each wagon has visited and estimates the shortest remaining route
through the others. A capped best-first search falls back to complete
iterative deepening if its route queue fills. Without gates, the planner
accounts for two-tick station waits and rejects early arrivals and collisions
as each route grows, including levels with buttons and channel switches.
Replay still decides whether button presses put switches on the required route.

For levels with stations, buttons, or gates, automatic search gives route
planning a finite state budget and then explores all wagons in one exact
simulation state. Rails are selected when an actor first needs to enter an
empty cell. The shared state includes device selections, station waits,
visited platforms, and arrival order. Both phases honor pause and stop; the
route phase tracks button-toggle parity even on levels without stations and
tries a route through a matching button first when a gate starts closed. The
joint phase uses a bounded cache and per-path cycle detection to control
memory and time. A successful placement also retains a verified full-budget
layout when enough rails can be connected to the wagon network. The former
recursive connected-placement search remains an explicit diagnostic fallback.

A wagon and its starting rail occupy separate logical layers. The rail
remains part of the permanent graph after the wagon moves, and routes may
later revisit that cell. Route pruning also distinguishes visited stations
and button-toggle parity, so a return after either change remains possible.

The current standalone ruleset expects one goal rail. Multiple uniquely
numbered wagons share that goal and must arrive in wagon-number order. The
versioned drawing format is intentionally separate from `level.json`, so new
whiteboard primitives and future level mechanics can be added without treating
an editable sketch as an authoritative solver level.
