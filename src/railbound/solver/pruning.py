"""Sound, deterministic pruning helpers for the placement search.

The graph in this module is deliberately an over-approximation of dynamic
behaviour.  Switches may use either output and gates are treated as open.  A
failed reachability check is therefore safe to prune; a successful check only
means that the simulator must still decide the candidate.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import count
from typing import Protocol

from railbound.geometry import CellCoord
from railbound.level import Actor, ArrivalRequirement, Level, Port, Station, TunnelEndpoint
from railbound.topology import RailPieceKind, RailPlacement, rail_piece_transitions


class PruningPredicate(Protocol):
    """A named, complete-placement predicate used by :func:`solve`.

    Returning ``True`` discards the candidate without a replay.  Custom
    predicates must be conservative: they may reject only placements that
    cannot solve the supplied level.
    """

    name: str

    def should_prune(self, level: Level, placement: RailPlacement) -> bool:
        """Return whether ``placement`` is provably unable to solve ``level``."""
        ...


@dataclass(frozen=True, slots=True)
class ConnectivityPruner:
    """Reject placements with no possible static route to every arrival."""

    name: str = "connectivity"

    def should_prune(self, level: Level, placement: RailPlacement) -> bool:
        """Return whether at least one required actor cannot reach its goal."""
        return not arrivals_are_reachable(level, placement)


@dataclass(frozen=True, slots=True)
class ForcedPlacementPruner:
    """Require buildable cells that every potential route must occupy."""

    required_cells: frozenset[CellCoord]
    name: str = "forced_placement"

    @classmethod
    def for_level(cls, level: Level) -> ForcedPlacementPruner:
        """Build the conservative forced-cell set for ``level``."""
        return cls(required_cells=forced_placement_cells(level))

    def should_prune(self, level: Level, placement: RailPlacement) -> bool:
        """Return whether a required buildable cell has no placed rail."""
        del level
        occupied = frozenset(rail.cell for rail in placement.rails)
        return not self.required_cells <= occupied


@dataclass(frozen=True, slots=True)
class _TraversalIndex:
    """Port transitions for one complete or partially specified placement."""

    exits: dict[tuple[CellCoord, Port], tuple[Port, ...]]
    accepted_ports: dict[CellCoord, frozenset[Port]]
    tunnels: dict[tuple[CellCoord, Port], tuple[CellCoord, Port]]


_PORTS: tuple[Port, ...] = (Port.NORTH, Port.EAST, Port.SOUTH, Port.WEST)
_OPPOSITE_PORT: dict[Port, Port] = {
    Port.NORTH: Port.SOUTH,
    Port.EAST: Port.WEST,
    Port.SOUTH: Port.NORTH,
    Port.WEST: Port.EAST,
}
_PORT_OFFSETS: dict[Port, tuple[int, int]] = {
    Port.NORTH: (-1, 0),
    Port.EAST: (0, 1),
    Port.SOUTH: (1, 0),
    Port.WEST: (0, -1),
}

type _TransitionCompatibility = Callable[
    [CellCoord, frozenset[tuple[Port, Port]]],
    bool,
]

_MAX_ROUTES_PER_ACTOR = 32
_MAX_NETWORKS_PER_ACTOR_ORDER = 128
PLANNING_STATES_PER_BATCH = 50_000


@dataclass(slots=True)
class PlanningContinuation:
    """Pause after equal numbers of explored route states without restarting."""

    wait_for_more: Callable[[], bool]
    on_state: Callable[[int], None] | None = None
    batch_size: int = PLANNING_STATES_PER_BATCH
    states_visited: int = 0

    def before_state(self) -> bool:
        if self.states_visited and self.states_visited % self.batch_size == 0:
            if not self.wait_for_more():
                return False
        self.states_visited += 1
        if self.on_state is not None:
            self.on_state(self.states_visited)
        return True


def arrivals_are_reachable(
    level: Level,
    placement: RailPlacement,
    *,
    open_cells: Iterable[CellCoord] = (),
) -> bool:
    """Return whether an over-approximated route exists for every arrival.

    ``open_cells`` represent not-yet-assigned buildable cells during partial
    search.  They accept every port and may connect any two distinct ports.
    This makes partial checks optimistic and therefore safe.
    """
    index = _build_traversal_index(level, placement, frozenset(open_cells))
    actors = {actor.id: actor for actor in level.actors}
    return all(
        _arrival_is_reachable(level, actors[requirement.actor_id], requirement, index)
        for requirement in level.win_condition.required_arrivals
    )


def reachable_build_frontier(
    level: Level,
    placement: RailPlacement,
) -> tuple[tuple[CellCoord, Port], ...]:
    """Return unoccupied buildable entries reachable from actor starts.

    Existing switches are traversed optimistically, as in reachability
    pruning.  The returned frontier may therefore contain extra branches, but
    it cannot omit a rail used by a valid replay.
    """
    index = _build_traversal_index(level, placement, frozenset())
    occupied = frozenset(rail.cell for rail in placement.rails)
    buildable = frozenset(level.buildable_cells) - occupied
    queue = deque((actor.cell, _OPPOSITE_PORT[Port(actor.direction)]) for actor in level.actors)
    visited = set(queue)
    frontier: set[tuple[CellCoord, Port]] = set()
    while queue:
        state = queue.popleft()
        tunnel_exit = index.tunnels.get(state)
        if tunnel_exit is not None:
            boundary_targets = (_boundary_target(level, *tunnel_exit),)
        else:
            cell, entry_port = state
            boundary_targets = tuple(
                _boundary_target(level, cell, exit_port)
                for exit_port in index.exits.get((cell, entry_port), ())
            )
        for target in boundary_targets:
            if target is None:
                continue
            target_cell, target_entry = target
            if target_entry in index.accepted_ports.get(target_cell, frozenset()):
                successor = (target_cell, target_entry)
                if successor not in visited:
                    visited.add(successor)
                    queue.append(successor)
            elif target_cell in buildable:
                frontier.add(target)
    return tuple(
        sorted(
            frontier,
            key=lambda item: (item[0].row, item[0].col, _PORTS.index(item[1])),
        )
    )


def reachable_goal_frontier(
    level: Level,
    placement: RailPlacement,
) -> tuple[tuple[CellCoord, Port], ...]:
    """Return buildable ports that extend the component connected to a goal.

    Traversal runs backward through the directed port graph from every arrival
    target. Therefore each returned cell can be attached directly to topology
    that already has a route to a goal.
    """
    index = _build_traversal_index(level, placement, frozenset())
    occupied = frozenset(rail.cell for rail in placement.rails)
    buildable = frozenset(level.buildable_cells) - occupied
    reverse_edges: dict[tuple[CellCoord, Port], set[tuple[CellCoord, Port]]] = {}
    for cell, ports in index.accepted_ports.items():
        for port in ports:
            state = (cell, port)
            for successor in _successors(level, state, index):
                reverse_edges.setdefault(successor, set()).add(state)

    target_states = {
        (requirement.target_cell, port)
        for requirement in level.win_condition.required_arrivals
        for port in (
            (requirement.entry_port,)
            if requirement.entry_port is not None
            else index.accepted_ports.get(requirement.target_cell, frozenset())
        )
    }
    queue = deque(target_states)
    reachable = set(queue)
    frontier: set[tuple[CellCoord, Port]] = set()
    while queue:
        cell, entry_port = queue.popleft()
        row_delta, col_delta = _PORT_OFFSETS[entry_port]
        predecessor = CellCoord(row=cell.row + row_delta, col=cell.col + col_delta)
        if predecessor in buildable:
            frontier.add((predecessor, _OPPOSITE_PORT[entry_port]))
        for previous in reverse_edges.get((cell, entry_port), set()):
            if previous not in reachable:
                reachable.add(previous)
                queue.append(previous)

    return tuple(
        sorted(
            frontier,
            key=lambda item: (item[0].row, item[0].col, _PORTS.index(item[1])),
        )
    )


def planned_route_transitions(
    level: Level,
    actor_order: Iterable[str],
    *,
    open_cells: Iterable[CellCoord] | None = None,
    transition_compatible: _TransitionCompatibility | None = None,
) -> (
    tuple[
        tuple[tuple[CellCoord, Port, Port], ...],
        tuple[tuple[str, int], ...],
    ]
    | None
):
    """Return the first complete compatible weighted route network, if any."""
    return next(
        iter_planned_route_transitions(
            level,
            actor_order,
            open_cells=open_cells,
            transition_compatible=transition_compatible,
        ),
        None,
    )


def iter_planned_route_transitions(
    level: Level,
    actor_order: Iterable[str],
    *,
    open_cells: Iterable[CellCoord] | None = None,
    transition_compatible: _TransitionCompatibility | None = None,
    continuation: PlanningContinuation | None = None,
    stop_requested: Callable[[], bool] | None = None,
    rail_capacity: int | None = None,
) -> Iterator[
    tuple[
        tuple[tuple[CellCoord, Port, Port], ...],
        tuple[tuple[str, int], ...],
    ]
]:
    """Yield compatible shared actor-to-goal networks by weighted route value.

    New buildable cells carry a shared-network cost, reused cells do not, and
    every movement step carries an actor-specific arrival-order cost. Earlier
    actors therefore prefer shorter routes while later actors prefer reuse.
    Per-cell transition compatibility is checked while routes are extended, so
    an impossible junction causes graph backtracking instead of rejection only
    after the whole network has been built.
    """
    buildable = (
        frozenset(level.buildable_cells)
        if open_cells is None
        else frozenset(open_cells) & frozenset(level.buildable_cells)
    )
    index = _build_traversal_index(
        level,
        RailPlacement(level_id=level.id),
        buildable,
    )
    actors = {actor.id: actor for actor in level.actors}
    requirements = {
        requirement.actor_id: requirement for requirement in level.win_condition.required_arrivals
    }
    priority_order = level.win_condition.arrival_order or tuple(requirements)
    priority_rank = {actor_id: rank for rank, actor_id in enumerate(priority_order)}
    new_cell_cost = len(requirements) + 1
    ordered_actor_ids = tuple(actor_order)
    static_timing = not (level.buttons or level.gates or level.stations)
    yielded_networks = 0
    seen_networks: set[tuple[tuple[int, int, str, str], ...]] = set()

    def plan_actor(
        actor_index: int,
        shared_cells: frozenset[CellCoord],
        transitions: frozenset[tuple[CellCoord, Port, Port]],
        arrival_steps: dict[str, int],
        routes_by_actor: dict[str, tuple[tuple[CellCoord, Port], ...]],
    ) -> Iterator[
        tuple[
            tuple[tuple[CellCoord, Port, Port], ...],
            tuple[tuple[str, int], ...],
        ]
    ]:
        nonlocal yielded_networks
        if stop_requested is not None and stop_requested():
            return
        if continuation is None and yielded_networks >= _MAX_NETWORKS_PER_ACTOR_ORDER:
            return
        if actor_index == len(ordered_actor_ids):
            ordered_transitions = tuple(
                sorted(
                    transitions,
                    key=lambda item: (
                        item[0].row,
                        item[0].col,
                        _PORTS.index(item[1]),
                        _PORTS.index(item[2]),
                    ),
                )
            )
            signature = tuple(
                (cell.row, cell.col, entry.value, exit_port.value)
                for cell, entry, exit_port in ordered_transitions
            )
            if signature in seen_networks:
                return
            seen_networks.add(signature)
            yielded_networks += 1
            yield (
                ordered_transitions,
                tuple((actor_id, arrival_steps[actor_id]) for actor_id in requirements),
            )
            return

        actor_id = ordered_actor_ids[actor_index]
        actor = actors[actor_id]
        requirement = requirements[actor_id]
        step_cost = max(1, len(priority_order) - priority_rank.get(actor_id, len(priority_order)))
        actor_rank = priority_rank.get(actor_id)
        minimum_steps = -1
        if static_timing and actor_rank is not None and actor_rank > 0:
            previous_actor_id = priority_order[actor_rank - 1]
            minimum_steps = arrival_steps.get(previous_actor_id, -1)
        for route, route_transitions in _iter_weighted_routes(
            level,
            actor,
            requirement,
            index,
            buildable,
            frozenset(shared_cells),
            transitions,
            step_cost=step_cost,
            new_cell_cost=new_cell_cost,
            minimum_steps=minimum_steps,
            required_cells=frozenset(
                _station_rail_cell(station)
                for station in level.stations
                if station.number == actor.number
            ),
            transition_compatible=transition_compatible,
            continuation=continuation,
            stop_requested=stop_requested,
            rail_capacity=rail_capacity,
        ):
            if static_timing and any(
                _routes_collide(route, previous_route)
                for previous_route in routes_by_actor.values()
            ):
                continue
            next_shared_cells = shared_cells | frozenset(
                state[0] for state in route if state[0] in buildable
            )
            if rail_capacity is not None and len(next_shared_cells) > rail_capacity:
                continue
            next_arrival_steps = dict(arrival_steps)
            next_arrival_steps[actor_id] = len(route) - 1
            next_routes_by_actor = dict(routes_by_actor)
            next_routes_by_actor[actor_id] = route
            yield from plan_actor(
                actor_index + 1,
                next_shared_cells,
                transitions | route_transitions,
                next_arrival_steps,
                next_routes_by_actor,
            )

    yield from plan_actor(0, frozenset(), frozenset(), {}, {})


def _routes_collide(
    first: tuple[tuple[CellCoord, Port], ...],
    second: tuple[tuple[CellCoord, Port], ...],
) -> bool:
    """Return whether two unit-speed routes collide before either arrives."""
    shared_ticks = min(len(first), len(second))
    for tick in range(1, shared_ticks):
        first_previous = first[tick - 1][0]
        first_cell = first[tick][0]
        second_previous = second[tick - 1][0]
        second_cell = second[tick][0]
        if first_cell == second_cell:
            return True
        if first_previous == second_cell and first_cell == second_previous:
            return True
    return False


def _iter_weighted_routes(
    level: Level,
    actor: Actor,
    requirement: ArrivalRequirement,
    index: _TraversalIndex,
    buildable: frozenset[CellCoord],
    shared_cells: frozenset[CellCoord],
    shared_transitions: frozenset[tuple[CellCoord, Port, Port]],
    *,
    step_cost: int,
    new_cell_cost: int,
    minimum_steps: int,
    required_cells: frozenset[CellCoord],
    transition_compatible: _TransitionCompatibility | None,
    continuation: PlanningContinuation | None,
    stop_requested: Callable[[], bool] | None,
    rail_capacity: int | None,
) -> Iterator[
    tuple[
        tuple[tuple[CellCoord, Port], ...],
        frozenset[tuple[CellCoord, Port, Port]],
    ]
]:
    """Yield least-cost simple port routes compatible with the shared graph."""
    start = (actor.cell, _OPPOSITE_PORT[Port(actor.direction)])
    sequence = count()
    queue: list[
        tuple[
            int,
            int,
            int,
            int,
            int,
            tuple[CellCoord, Port],
            tuple[tuple[CellCoord, Port], ...],
            frozenset[tuple[CellCoord, Port, Port]],
            frozenset[CellCoord],
        ]
    ] = [
        (
            0,
            0,
            start[0].row,
            start[0].col,
            next(sequence),
            start,
            (start,),
            frozenset(),
            frozenset(),
        )
    ]
    yielded_routes = 0
    while queue:
        if stop_requested is not None and stop_requested():
            return
        if continuation is not None and not continuation.before_state():
            return
        (
            distance,
            steps,
            _row,
            _col,
            _sequence,
            state,
            route,
            route_transitions,
            new_cells,
        ) = heappop(queue)
        cell, entry_port = state
        if (
            steps > minimum_steps
            and cell == requirement.target_cell
            and (requirement.entry_port is None or entry_port is requirement.entry_port)
        ):
            if not required_cells <= {route_cell for route_cell, _ in route}:
                continue
            yield route, route_transitions
            yielded_routes += 1
            if continuation is None and yielded_routes >= _MAX_ROUTES_PER_ACTOR:
                return
            continue
        visited_states = set(route)
        for successor in _successors(level, state, index):
            successor_cell, successor_port = successor
            # A wagon occupies a separate dynamic layer above permanent track.
            # Returning to a wagon's vacated start (or another rail cell) from
            # a different side is legal; only an identical port-state cycle is
            # useless for static route planning.
            if successor in visited_states:
                continue
            next_route_transitions = route_transitions
            if cell in buildable:
                exit_port = _OPPOSITE_PORT[successor_port]
                next_route_transitions = route_transitions | {(cell, entry_port, exit_port)}
                used_ports = {
                    port
                    for transition_cell, transition_entry, transition_exit in (
                        shared_transitions | next_route_transitions
                    )
                    if transition_cell == cell
                    for port in (transition_entry, transition_exit)
                }
                if len(used_ports) > 3:
                    continue
                cell_transitions = frozenset(
                    (transition_entry, transition_exit)
                    for transition_cell, transition_entry, transition_exit in (
                        shared_transitions | next_route_transitions
                    )
                    if transition_cell == cell
                )
                if transition_compatible is not None and not transition_compatible(
                    cell, cell_transitions
                ):
                    continue
            is_new_cell = (
                successor_cell in buildable
                and successor_cell not in shared_cells
                and successor_cell not in new_cells
            )
            if (
                is_new_cell
                and rail_capacity is not None
                and len(shared_cells) + len(new_cells) >= rail_capacity
            ):
                continue
            next_new_cells = new_cells | frozenset((successor_cell,)) if is_new_cell else new_cells
            candidate = distance + step_cost
            if is_new_cell:
                candidate += new_cell_cost
            successor_steps = steps + 1
            heappush(
                queue,
                (
                    candidate,
                    successor_steps,
                    successor_cell.row,
                    successor_cell.col,
                    next(sequence),
                    successor,
                    (*route, successor),
                    next_route_transitions,
                    next_new_cells,
                ),
            )


def _station_rail_cell(station: Station) -> CellCoord:
    """Return the rail cell pointed to by a station."""
    row_delta, col_delta = _PORT_OFFSETS[station.direction]
    return CellCoord(row=station.cell.row + row_delta, col=station.cell.col + col_delta)


def forced_placement_cells(level: Level) -> frozenset[CellCoord]:
    """Return buildable cells that every coarse actor-to-goal route needs.

    Station targets on buildable cells are required. Actor starts and arrival
    targets without an existing traversable object are also required. Other
    cells are included when removing them disconnects an actor from its
    target in an optimistic cell graph. Tunnel pairs provide extra edges.
    """
    buildable = frozenset(level.buildable_cells)
    existing = {
        *(track.cell for track in level.fixed_tracks),
        *(switch.cell for switch in level.switches),
        *(endpoint.cell for endpoint in level.tunnel_endpoints),
    }
    actors = {actor.id: actor for actor in level.actors}
    required: set[CellCoord] = {
        cell for station in level.stations if (cell := _station_rail_cell(station)) in buildable
    }
    for requirement in level.win_condition.required_arrivals:
        actor_cell = actors[requirement.actor_id].cell
        if actor_cell in buildable and actor_cell not in existing:
            required.add(actor_cell)
        if requirement.target_cell in buildable and requirement.target_cell not in existing:
            required.add(requirement.target_cell)

    nodes = frozenset((*buildable, *existing))
    neighbours = _cell_neighbours(level, nodes)
    for requirement in level.win_condition.required_arrivals:
        start = actors[requirement.actor_id].cell
        target = requirement.target_cell
        if start == target or not _cell_path_exists(start, target, neighbours):
            continue
        for cell in buildable - existing - {start, target}:
            if not _cell_path_exists(start, target, neighbours, blocked=cell):
                required.add(cell)
    return frozenset(required)


def minimum_required_rails(level: Level) -> int:
    """Return a safe lower bound from optimistic shared-target networks."""
    return minimum_additional_rails(level)


def minimum_additional_rails(
    level: Level,
    occupied_cells: Iterable[CellCoord] = (),
) -> int:
    """Return the least optimistic rail count still needed from a partial graph."""
    buildable = frozenset(level.buildable_cells)
    existing = {
        *(track.cell for track in level.fixed_tracks),
        *(switch.cell for switch in level.switches),
        *(endpoint.cell for endpoint in level.tunnel_endpoints),
    }
    nodes = frozenset((*buildable, *existing))
    neighbours = _cell_neighbours(level, nodes)
    rail_required = buildable - existing - frozenset(occupied_cells)
    actors = {actor.id: actor for actor in level.actors}
    starts_by_target: dict[CellCoord, set[CellCoord]] = {}
    for requirement in level.win_condition.required_arrivals:
        starts_by_target.setdefault(requirement.target_cell, set()).add(
            actors[requirement.actor_id].cell
        )
    lower_bounds = (
        _minimum_connected_buildable_cells(
            (*starts, target),
            neighbours,
            rail_required,
        )
        for target, starts in starts_by_target.items()
    )
    return max(lower_bounds, default=0)


def searchable_buildable_cells(
    level: Level,
    *,
    maximum_rails: int | None = None,
) -> frozenset[CellCoord]:
    """Return cells usable by a start-to-goal graph within the rail budget.

    Unassigned cells may connect any two distinct ports, switches may use any
    branch, and gates are treated as open.  Fixed rail ports, oriented arrival
    entries, obstacles, exclusions, and tunnel transfers remain authoritative.
    A cell must be reachable from a required actor and able to reach that
    actor's goal.  When ``maximum_rails`` is supplied, a node-weighted Steiner
    lower bound must also fit every terminal and the cell into that budget.
    Failing either optimistic test proves that the cell cannot participate in
    a successful placement.
    """
    buildable = frozenset(level.buildable_cells)
    index = _build_traversal_index(
        level,
        RailPlacement(level_id=level.id),
        buildable,
    )
    reverse_edges: dict[tuple[CellCoord, Port], set[tuple[CellCoord, Port]]] = {}
    for cell, ports in index.accepted_ports.items():
        for port in ports:
            state = (cell, port)
            for successor in _successors(level, state, index):
                reverse_edges.setdefault(successor, set()).add(state)

    actors = {actor.id: actor for actor in level.actors}
    viable: set[CellCoord] = set()
    starts_by_target: dict[CellCoord, set[CellCoord]] = {}
    for requirement in level.win_condition.required_arrivals:
        actor = actors[requirement.actor_id]
        start = (actor.cell, _OPPOSITE_PORT[Port(actor.direction)])
        forward = _reachable_states(level, index, (start,))
        target_states = tuple(
            (requirement.target_cell, port)
            for port in (
                (requirement.entry_port,)
                if requirement.entry_port is not None
                else index.accepted_ports.get(requirement.target_cell, frozenset())
            )
        )
        backward = _reverse_reachable_states(target_states, reverse_edges)
        viable.update(
            cell
            for cell in buildable
            if any((cell, port) in forward and (cell, port) in backward for port in _PORTS)
        )
        starts_by_target.setdefault(requirement.target_cell, set()).add(actor.cell)

    if maximum_rails is None:
        return frozenset(viable)

    existing = {
        *(track.cell for track in level.fixed_tracks),
        *(switch.cell for switch in level.switches),
        *(endpoint.cell for endpoint in level.tunnel_endpoints),
    }
    nodes = frozenset((*buildable, *existing))
    neighbours = _cell_neighbours(level, nodes)
    rail_required = buildable - existing
    return frozenset(
        cell
        for cell in viable
        if any(
            _minimum_connected_buildable_cells(
                (*starts, target, cell),
                neighbours,
                rail_required,
            )
            <= maximum_rails
            for target, starts in starts_by_target.items()
        )
    )


def _reachable_states(
    level: Level,
    index: _TraversalIndex,
    starts: Iterable[tuple[CellCoord, Port]],
) -> set[tuple[CellCoord, Port]]:
    """Return optimistic port states reachable from ``starts``."""
    queue = deque(starts)
    reachable = set(queue)
    while queue:
        for successor in _successors(level, queue.popleft(), index):
            if successor not in reachable:
                reachable.add(successor)
                queue.append(successor)
    return reachable


def _reverse_reachable_states(
    targets: Iterable[tuple[CellCoord, Port]],
    reverse_edges: dict[tuple[CellCoord, Port], set[tuple[CellCoord, Port]]],
) -> set[tuple[CellCoord, Port]]:
    """Return optimistic port states that can reach ``targets``."""
    queue = deque(targets)
    reachable = set(queue)
    while queue:
        for predecessor in reverse_edges.get(queue.popleft(), set()):
            if predecessor not in reachable:
                reachable.add(predecessor)
                queue.append(predecessor)
    return reachable


def _build_traversal_index(
    level: Level,
    placement: RailPlacement,
    open_cells: frozenset[CellCoord],
) -> _TraversalIndex:
    exits: dict[tuple[CellCoord, Port], tuple[Port, ...]] = {}
    accepted: dict[CellCoord, set[Port]] = {}

    for track in level.fixed_tracks:
        accepted.setdefault(track.cell, set()).update(track.ports)
        for transition in track.transitions:
            _add_transition(exits, track.cell, transition.entry_port, transition.exit_port)
    for rail in placement.rails:
        transitions = rail_piece_transitions(
            rail.piece_kind,
            rail.orientation,
            rail.switch_output,
        )
        ports = {
            port
            for transition in transitions
            for port in (transition.entry_port, transition.exit_port)
        }
        accepted.setdefault(rail.cell, set()).update(ports)
        if rail.piece_kind is RailPieceKind.SWITCH:
            selected_output = rail.switch_output
            assert selected_output is not None
            other_output = _OPPOSITE_PORT[selected_output]
            exits[(rail.cell, rail.orientation)] = (selected_output,)
            exits[(rail.cell, selected_output)] = (rail.orientation,)
            exits[(rail.cell, other_output)] = (selected_output,)
        else:
            for transition in transitions:
                _add_transition(exits, rail.cell, transition.entry_port, transition.exit_port)
    for cell in open_cells:
        accepted[cell] = set(_PORTS)
        for entry_port in _PORTS:
            exits[(cell, entry_port)] = tuple(port for port in _PORTS if port is not entry_port)

    for switch in level.switches:
        ports = (switch.entry_port, *switch.output_ports)
        accepted[switch.cell] = set(ports)
        for entry_port in ports:
            exits[(switch.cell, entry_port)] = tuple(
                exit_port for exit_port in ports if exit_port is not entry_port
            )

    endpoints_by_pair: dict[str, list[TunnelEndpoint]] = {}
    for endpoint in level.tunnel_endpoints:
        accepted.setdefault(endpoint.cell, set()).add(endpoint.entry_port)
        endpoints_by_pair.setdefault(endpoint.pair_id, []).append(endpoint)
    tunnels: dict[tuple[CellCoord, Port], tuple[CellCoord, Port]] = {}
    for endpoints in endpoints_by_pair.values():
        first, second = endpoints
        tunnels[(first.cell, first.entry_port)] = (second.cell, second.exit_port)
        tunnels[(second.cell, second.entry_port)] = (first.cell, first.exit_port)

    return _TraversalIndex(
        exits=exits,
        accepted_ports={cell: frozenset(ports) for cell, ports in accepted.items()},
        tunnels=tunnels,
    )


def _add_transition(
    exits: dict[tuple[CellCoord, Port], tuple[Port, ...]],
    cell: CellCoord,
    first: Port,
    second: Port,
) -> None:
    exits[(cell, first)] = (second,)
    exits[(cell, second)] = (first,)


def _arrival_is_reachable(
    level: Level,
    actor: Actor,
    requirement: ArrivalRequirement,
    index: _TraversalIndex,
) -> bool:
    start = (actor.cell, _OPPOSITE_PORT[Port(actor.direction)])
    queue = deque((start,))
    visited = {start}
    while queue:
        state = queue.popleft()
        for successor in _successors(level, state, index):
            cell, entry_port = successor
            if cell == requirement.target_cell and (
                requirement.entry_port is None or entry_port is requirement.entry_port
            ):
                return True
            if successor not in visited:
                visited.add(successor)
                queue.append(successor)
    return False


def _successors(
    level: Level,
    state: tuple[CellCoord, Port],
    index: _TraversalIndex,
) -> tuple[tuple[CellCoord, Port], ...]:
    tunnel_exit = index.tunnels.get(state)
    if tunnel_exit is not None:
        source_cell, exit_port = tunnel_exit
        target = _cross_boundary(level, source_cell, exit_port, index)
        return () if target is None else (target,)

    cell, entry_port = state
    successors: list[tuple[CellCoord, Port]] = []
    for exit_port in index.exits.get((cell, entry_port), ()):
        target = _cross_boundary(level, cell, exit_port, index)
        if target is not None:
            successors.append(target)
    return tuple(successors)


def _cross_boundary(
    level: Level,
    cell: CellCoord,
    exit_port: Port,
    index: _TraversalIndex,
) -> tuple[CellCoord, Port] | None:
    target = _boundary_target(level, cell, exit_port)
    if target is None:
        return None
    target_cell, entry_port = target
    if entry_port not in index.accepted_ports.get(target_cell, frozenset()):
        return None
    return target


def _boundary_target(
    level: Level,
    cell: CellCoord,
    exit_port: Port,
) -> tuple[CellCoord, Port] | None:
    """Return the adjacent cell entry without requiring existing topology."""
    row_delta, col_delta = _PORT_OFFSETS[exit_port]
    target_cell = CellCoord(row=cell.row + row_delta, col=cell.col + col_delta)
    if not level.is_in_bounds(target_cell):
        return None
    entry_port = _OPPOSITE_PORT[exit_port]
    return target_cell, entry_port


def _cell_neighbours(
    level: Level,
    nodes: frozenset[CellCoord],
) -> dict[CellCoord, frozenset[CellCoord]]:
    neighbours: dict[CellCoord, set[CellCoord]] = {cell: set() for cell in nodes}
    for cell in nodes:
        for port in _PORTS:
            row_delta, col_delta = _PORT_OFFSETS[port]
            candidate = CellCoord(row=cell.row + row_delta, col=cell.col + col_delta)
            if candidate in nodes:
                neighbours[cell].add(candidate)
    endpoints_by_pair: dict[str, list[CellCoord]] = {}
    for endpoint in level.tunnel_endpoints:
        endpoints_by_pair.setdefault(endpoint.pair_id, []).append(endpoint.cell)
    for endpoints in endpoints_by_pair.values():
        first, second = endpoints
        neighbours[first].add(second)
        neighbours[second].add(first)
    return {cell: frozenset(values) for cell, values in neighbours.items()}


def _cell_path_exists(
    start: CellCoord,
    target: CellCoord,
    neighbours: dict[CellCoord, frozenset[CellCoord]],
    *,
    blocked: CellCoord | None = None,
) -> bool:
    if start == blocked or target == blocked or start not in neighbours or target not in neighbours:
        return False
    queue = deque((start,))
    visited = {start}
    while queue:
        cell = queue.popleft()
        if cell == target:
            return True
        for neighbour in neighbours[cell]:
            if neighbour != blocked and neighbour not in visited:
                visited.add(neighbour)
                queue.append(neighbour)
    return False


def _minimum_connected_buildable_cells(
    terminals: Iterable[CellCoord],
    neighbours: dict[CellCoord, frozenset[CellCoord]],
    buildable: frozenset[CellCoord],
) -> int:
    """Find the least rail cost of an optimistic network joining terminals.

    This is a node-weighted Steiner-tree dynamic program.  It is used only for
    actors that share an arrival target; separate targets may legally use
    separate networks, so their bounds are combined with ``max`` by the caller.
    """
    ordered_terminals = tuple(sorted(set(terminals), key=lambda cell: (cell.row, cell.col)))
    if not ordered_terminals or any(cell not in neighbours for cell in ordered_terminals):
        return 0

    node_cost = {cell: int(cell in buildable) for cell in neighbours}
    unreachable = len(buildable) + 1
    mask_count = 1 << len(ordered_terminals)
    distances_by_mask: list[dict[CellCoord, int]] = [dict() for _ in range(mask_count)]

    for index, terminal in enumerate(ordered_terminals):
        distances_by_mask[1 << index] = _minimum_network_distances(
            neighbours,
            node_cost,
            {terminal: node_cost[terminal]},
        )

    for mask in range(1, mask_count):
        if mask & (mask - 1) == 0:
            continue
        merged: dict[CellCoord, int] = {}
        subset = (mask - 1) & mask
        while subset:
            complement = mask ^ subset
            if subset < complement:
                first = distances_by_mask[subset]
                second = distances_by_mask[complement]
                for cell in first.keys() & second.keys():
                    candidate = first[cell] + second[cell] - node_cost[cell]
                    if candidate < merged.get(cell, unreachable):
                        merged[cell] = candidate
            subset = (subset - 1) & mask
        distances_by_mask[mask] = _minimum_network_distances(
            neighbours,
            node_cost,
            merged,
        )

    result = min(distances_by_mask[-1].values(), default=unreachable)
    return 0 if result == unreachable else result


def _minimum_network_distances(
    neighbours: dict[CellCoord, frozenset[CellCoord]],
    node_cost: dict[CellCoord, int],
    initial: dict[CellCoord, int],
) -> dict[CellCoord, int]:
    """Propagate node-weighted network costs from one or more roots."""
    distances = dict(initial)
    queue = [(distance, cell.row, cell.col, cell) for cell, distance in initial.items()]
    heapify(queue)
    while queue:
        distance, _row, _col, cell = heappop(queue)
        if distance != distances[cell]:
            continue
        for neighbour in neighbours[cell]:
            candidate = distance + node_cost[neighbour]
            if candidate >= distances.get(neighbour, candidate + 1):
                continue
            distances[neighbour] = candidate
            heappush(queue, (candidate, neighbour.row, neighbour.col, neighbour))
    return distances


__all__ = [
    "ConnectivityPruner",
    "ForcedPlacementPruner",
    "PruningPredicate",
    "arrivals_are_reachable",
    "forced_placement_cells",
    "iter_planned_route_transitions",
    "minimum_additional_rails",
    "minimum_required_rails",
    "planned_route_transitions",
    "reachable_build_frontier",
    "reachable_goal_frontier",
    "searchable_buildable_cells",
]
