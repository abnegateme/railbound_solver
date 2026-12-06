"""Deterministic, simulator-authoritative search over rail placements."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import lru_cache
from itertools import permutations
from time import perf_counter
from typing import Protocol

from railbound.geometry import CellCoord
from railbound.level import Level, Port
from railbound.simulation import (
    FailureReason,
    SimulationEvent,
    SimulationOptions,
    SimulationResult,
    SimulationState,
    SimulationStatus,
    SwitchState,
    initial_state,
    simulate,
    step,
)
from railbound.solver.pruning import (
    ConnectivityPruner,
    ForcedPlacementPruner,
    PlanningContinuation,
    PruningPredicate,
    arrivals_are_reachable,
    forced_placement_cells,
    minimum_additional_rails,
    minimum_required_rails,
    iter_planned_route_transitions,
    reachable_build_frontier,
    reachable_goal_frontier,
    searchable_buildable_cells,
)
from railbound.topology import (
    CompiledBoard,
    PlacedRail,
    RailPieceKind,
    RailPlacement,
    _compile_placed_rail,
    _compile_placed_switch,
    compile_board,
    rail_piece_transitions,
)


class SolverStatus(StrEnum):
    """The reason a baseline search stopped."""

    SOLVED = "solved"
    UNSOLVABLE = "unsolvable"
    LIMIT_REACHED = "limit_reached"
    STOPPED = "stopped"


class SolverSearchMode(StrEnum):
    """Select route planning, joint state search, or automatic dispatch."""

    AUTO = "auto"
    ROUTES = "routes"
    JOINT = "joint"


class CandidateOutcome(StrEnum):
    """How one visualized state left the deterministic search."""

    EXPLORING = "exploring"
    BRANCH_PRUNED = "branch_pruned"
    PRUNED = "pruned"
    FAILED = "failed"
    SUCCEEDED = "succeeded"


@dataclass(frozen=True, slots=True)
class SolverLimits:
    """Deterministic bounds for one call to :func:`solve`.

    ``max_placements`` limits complete candidates considered, including ones
    rejected by complete-placement pruning.  ``max_rails`` limits the largest
    candidate independently of the level inventory.  ``max_ticks`` bounds
    each replay.
    """

    max_placements: int | None = None
    max_rails: int | None = None
    max_ticks: int = 10_000

    def __post_init__(self) -> None:
        """Reject nonsensical bounds before search begins."""
        if self.max_placements is not None and self.max_placements < 0:
            raise ValueError("max_placements must be non-negative or None")
        if self.max_rails is not None and self.max_rails < 0:
            raise ValueError("max_rails must be non-negative or None")
        if self.max_ticks <= 0:
            raise ValueError("max_ticks must be greater than zero")


@dataclass(frozen=True, slots=True)
class SolverOptions:
    """Search optimizations that do not alter simulator semantics.

    Auto mode uses bounded route planning before exact joint state search on
    levels with stations, buttons, or gates. Baseline mode remains available
    for benchmarks. Custom predicates must reject only impossible placements.
    """

    connectivity_pruning: bool = True
    forced_placements: bool = True
    heuristic_ordering: bool = True
    transposition_cache: bool = True
    constructive_search: bool = True
    solution_optimization: bool = True
    constructive_fallback: bool = False
    pruning_predicates: tuple[PruningPredicate, ...] = ()
    retain_unoptimized_solution: bool = False
    search_mode: SolverSearchMode = SolverSearchMode.AUTO
    route_state_budget: int = 100_000
    joint_cache_size: int = 20_000

    def __post_init__(self) -> None:
        """Validate the search mode and positive resource bounds."""
        try:
            mode = SolverSearchMode(self.search_mode)
        except (TypeError, ValueError) as error:
            raise ValueError("search_mode must be auto, routes, or joint") from error
        object.__setattr__(self, "search_mode", mode)
        if self.route_state_budget <= 0:
            raise ValueError("route_state_budget must be greater than zero")
        if self.joint_cache_size <= 0:
            raise ValueError("joint_cache_size must be greater than zero")

    @classmethod
    def baseline(cls) -> SolverOptions:
        """Return frontier search without optional pruning or caching."""
        return cls(
            connectivity_pruning=False,
            forced_placements=False,
            heuristic_ordering=False,
            transposition_cache=False,
            constructive_search=False,
            solution_optimization=False,
            constructive_fallback=False,
        )


@dataclass(frozen=True, slots=True)
class SearchStats:
    """Counters collected without changing solver or simulator semantics."""

    placements_considered: int
    simulations: int
    runtime_states_visited: int
    events_emitted: int
    maximum_rails_considered: int
    connectivity_branches_pruned: int = 0
    connectivity_placements_pruned: int = 0
    forced_cells: int = 0
    forced_placements_pruned: int = 0
    custom_placements_pruned: int = 0
    transposition_hits: int = 0
    elapsed_seconds: float = 0.0
    partial_states_visited: int = 0
    planning_states_visited: int = 0

    @property
    def generated_placements(self) -> int:
        """Return the number of generated candidates considered by the solver."""
        return self.placements_considered

    @property
    def placements_pruned(self) -> int:
        """Return the number of complete candidates removed before replay."""
        return (
            self.connectivity_placements_pruned
            + self.forced_placements_pruned
            + self.custom_placements_pruned
        )

    @property
    def search_steps(self) -> int:
        """Return the broadest available count of explored search states."""
        return max(
            self.planning_states_visited,
            self.partial_states_visited,
            self.placements_considered,
        )


SolverStatistics = SearchStats


@dataclass(frozen=True, slots=True)
class SolverSolution:
    """One simulator-verified solution discovered during a search."""

    placement: RailPlacement
    simulation: SimulationResult
    trace: tuple[SimulationEvent, ...]
    placements_considered: int
    elapsed_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class SolverResult:
    """Verified solutions and counters from one deterministic search.

    The legacy singular fields contain the first verified solution. An
    unsolved result leaves them empty, while the counters still describe every
    attempted candidate.
    """

    status: SolverStatus
    placement: RailPlacement | None
    simulation: SimulationResult | None
    trace: tuple[SimulationEvent, ...]
    statistics: SearchStats
    solutions: tuple[SolverSolution, ...] = ()

    @property
    def solved(self) -> bool:
        """Return whether this result contains a simulator-verified solution."""
        return self.placement is not None

    @property
    def succeeded(self) -> bool:
        """Return ``True`` when the contained simulation reached success."""
        return self.solved


@dataclass(frozen=True, slots=True)
class SolverProgress:
    """One search state exposed for interactive visualization."""

    placement: RailPlacement
    outcome: CandidateOutcome
    placements_considered: int
    simulations: int
    branches_pruned: int = 0
    open_cells: tuple[CellCoord, ...] = ()
    partial_states_visited: int = 0
    planning_states_visited: int = 0
    target_rail_count: int | None = None

    @property
    def search_steps(self) -> int:
        """Return a monotonic count suitable for sampling search progress."""
        return max(
            self.planning_states_visited,
            self.partial_states_visited,
            self.placements_considered,
        )

    @property
    def rail_layer(self) -> int:
        """Return the exact-size placement layer currently being searched."""
        if self.target_rail_count is not None:
            return self.target_rail_count
        return len(self.placement.rails)


class SolverProgressObserver(Protocol):
    """Receive deterministic candidate updates without influencing search order."""

    def __call__(self, progress: SolverProgress, /) -> None: ...


class SolverSolutionObserver(Protocol):
    """Receive each verified solution without influencing search order."""

    def __call__(self, solution: SolverSolution, /) -> None: ...


class SolverStopPredicate(Protocol):
    """Return whether the active search should stop cooperatively."""

    def __call__(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class SearchBenchmark:
    """Baseline and optimized results produced under identical limits."""

    baseline: SolverResult
    optimized: SolverResult

    @property
    def simulations_saved(self) -> int:
        """Return how many simulator replays optimization avoided."""
        return self.baseline.statistics.simulations - self.optimized.statistics.simulations

    @property
    def runtime_states_saved(self) -> int:
        """Return how many runtime states optimization avoided visiting."""
        return (
            self.baseline.statistics.runtime_states_visited
            - self.optimized.statistics.runtime_states_visited
        )


_PIECE_KINDS: tuple[RailPieceKind, ...] = (
    RailPieceKind.STRAIGHT,
    RailPieceKind.CURVE,
    RailPieceKind.SWITCH,
    RailPieceKind.CROSSING,
)
_ORIENTATIONS: dict[RailPieceKind, tuple[Port, ...]] = {
    RailPieceKind.STRAIGHT: (Port.NORTH, Port.EAST),
    RailPieceKind.CURVE: (Port.NORTH, Port.EAST, Port.SOUTH, Port.WEST),
    RailPieceKind.SWITCH: (Port.NORTH, Port.EAST, Port.SOUTH, Port.WEST),
    RailPieceKind.CROSSING: (Port.NORTH,),
}
_SWITCH_OUTPUTS: dict[Port, tuple[Port, Port]] = {
    Port.NORTH: (Port.EAST, Port.WEST),
    Port.EAST: (Port.SOUTH, Port.NORTH),
    Port.SOUTH: (Port.WEST, Port.EAST),
    Port.WEST: (Port.NORTH, Port.SOUTH),
}
_PORT_OFFSETS: dict[Port, tuple[int, int]] = {
    Port.NORTH: (-1, 0),
    Port.EAST: (0, 1),
    Port.SOUTH: (1, 0),
    Port.WEST: (0, -1),
}
type _RailOption = tuple[RailPieceKind, Port, Port | None]
type _JointNode = tuple[RailPlacement, SimulationState, CompiledBoard]
type _JointSignature = tuple[object, ...]


@dataclass(slots=True)
class _SearchCounters:
    """Mutable counters kept private while the public result stays immutable."""

    placements_considered: int = 0
    simulations: int = 0
    runtime_states_visited: int = 0
    events_emitted: int = 0
    maximum_rails_considered: int = 0
    partial_states_visited: int = 0
    planning_states_visited: int = 0
    connectivity_branches_pruned: int = 0
    connectivity_placements_pruned: int = 0
    forced_cells: int = 0
    forced_placements_pruned: int = 0
    custom_placements_pruned: int = 0
    transposition_hits: int = 0


@dataclass(frozen=True, slots=True)
class _ReplaySummary:
    """Only the successful replay and counters needed by placement search."""

    simulation: SimulationResult | None
    runtime_states_visited: int
    events_emitted: int
    transposition_hits: int = 0


def iter_placement_candidates(
    level: Level, *, max_rails: int | None = None
) -> Iterator[RailPlacement]:
    """Yield connected placements in canonical descending-budget order.

    Candidates start at the usable inventory capacity and decrease to the
    optimistic shared-network lower bound. Every added rail must continue the
    port frontier reachable from an actor start. Shapes use the declared
    :class:`RailPieceKind` order and clockwise orientations; topologically
    duplicate rotations are omitted.
    """
    if max_rails is not None and max_rails < 0:
        raise ValueError("max_rails must be non-negative or None")

    kind_limits = _kind_limits(level)
    initial_cells = tuple(sorted(searchable_buildable_cells(level), key=_cell_key))
    capacity = _placement_capacity(level, cells=initial_cells, kind_limits=kind_limits)
    if max_rails is not None:
        capacity = min(capacity, max_rails)
    cells = tuple(
        sorted(
            searchable_buildable_cells(level, maximum_rails=capacity),
            key=_cell_key,
        )
    )
    capacity = min(capacity, len(cells))

    minimum_rails = minimum_required_rails(level)
    for rail_count in range(capacity, minimum_rails - 1, -1):
        yield from _connected_placements_with_rail_count(
            level,
            rail_count=rail_count,
            kind_limits=kind_limits,
        )


def solve(
    level: Level,
    limits: SolverLimits | None = None,
    options: SolverOptions | None = None,
    progress_observer: SolverProgressObserver | None = None,
    solution_observer: SolverSolutionObserver | None = None,
    stop_requested: SolverStopPredicate | None = None,
    *,
    find_all: bool = False,
    continue_planning: Callable[[], bool] | None = None,
) -> SolverResult:
    """Find simulator-verified placements within ``limits``.

    By default the first constructed solution is greedily reduced and returned.
    ``retain_unoptimized_solution=True`` also keeps the verified placement
    before reduction, allowing both versions to be selected.
    ``find_all=True`` continues through every canonical connected candidate
    produced by the constructive search or until ``stop_requested`` returns
    true. ``solution_observer`` receives every verified solution immediately.
    Candidate construction order is stable. ``continue_planning`` is
    called after each equal batch of route-state expansions; returning true
    resumes the same search without replaying explored states.
    """
    active_limits = limits or SolverLimits()
    active_options = options or SolverOptions()
    started_at = perf_counter()

    def resume_planning() -> bool:
        nonlocal started_at
        assert continue_planning is not None
        paused_at = perf_counter()
        try:
            return continue_planning()
        finally:
            started_at += perf_counter() - paused_at

    natural_capacity = _placement_capacity(
        level,
        cells=tuple(sorted(searchable_buildable_cells(level), key=_cell_key)),
        kind_limits=_kind_limits(level),
    )
    placement_limit = active_limits.max_placements
    counters = _SearchCounters()

    def record_planning_state(count: int) -> None:
        counters.planning_states_visited = count

    solutions: list[SolverSolution] = []
    seen_solutions: set[tuple[tuple[int, int, str, str, str], ...]] = set()

    def retain_verified(placement: RailPlacement, replay: _ReplaySummary) -> None:
        simulation = replay.simulation
        assert simulation is not None and simulation.succeeded
        signature = _placement_key(placement)
        if signature in seen_solutions:
            return
        seen_solutions.add(signature)
        solution = SolverSolution(
            placement=placement,
            simulation=simulation,
            trace=simulation.events,
            placements_considered=counters.placements_considered,
            elapsed_seconds=perf_counter() - started_at,
        )
        solutions.append(solution)
        if solution_observer is not None:
            solution_observer(solution)

    predicates = active_options.pruning_predicates
    connectivity_pruner = ConnectivityPruner()
    forced_pruner = ForcedPlacementPruner.for_level(level)
    candidates: Iterator[RailPlacement]
    if active_options.constructive_search:
        needs_continuation = continue_planning is not None or (
            active_options.search_mode is SolverSearchMode.AUTO and _has_stateful_devices(level)
        )
        continuation = (
            PlanningContinuation(
                resume_planning if continue_planning is not None else lambda: True,
                on_state=record_planning_state,
            )
            if needs_continuation
            else None
        )
        candidates = _iter_planned_then_constructive_candidates(
            level,
            max_rails=active_limits.max_rails,
            max_ticks=active_limits.max_ticks,
            options=active_options,
            counters=counters,
            progress_observer=progress_observer,
            stop_requested=stop_requested,
            continuation=continuation,
        )
    elif (
        active_options.connectivity_pruning
        or active_options.forced_placements
        or active_options.heuristic_ordering
    ):
        candidates = _iter_optimized_candidates(
            level,
            max_rails=active_limits.max_rails,
            options=active_options,
            counters=counters,
            progress_observer=progress_observer,
            stop_requested=stop_requested,
        )
    else:
        candidates = iter_placement_candidates(level, max_rails=active_limits.max_rails)

    if placement_limit == 0:
        return _result(
            status=SolverStatus.LIMIT_REACHED,
            counters=counters,
            started_at=started_at,
        )

    for placement in candidates:
        if _should_stop(stop_requested):
            return _result(
                status=SolverStatus.STOPPED,
                counters=counters,
                started_at=started_at,
                solutions=solutions,
            )
        if placement_limit is not None and counters.placements_considered >= placement_limit:
            return _result(
                status=SolverStatus.LIMIT_REACHED,
                counters=counters,
                started_at=started_at,
                solutions=solutions,
            )

        counters.placements_considered += 1
        counters.maximum_rails_considered = max(
            counters.maximum_rails_considered, len(placement.rails)
        )
        if active_options.forced_placements and forced_pruner.should_prune(level, placement):
            counters.forced_placements_pruned += 1
            _notify_progress(progress_observer, placement, CandidateOutcome.PRUNED, counters)
            continue
        if active_options.connectivity_pruning and connectivity_pruner.should_prune(
            level, placement
        ):
            counters.connectivity_placements_pruned += 1
            _notify_progress(progress_observer, placement, CandidateOutcome.PRUNED, counters)
            continue
        if any(predicate.should_prune(level, placement) for predicate in predicates):
            counters.custom_placements_pruned += 1
            _notify_progress(progress_observer, placement, CandidateOutcome.PRUNED, counters)
            continue

        replay = _replay_candidate(
            level,
            placement,
            max_ticks=active_limits.max_ticks,
            use_transposition_cache=active_options.transposition_cache,
        )
        counters.simulations += 1
        counters.runtime_states_visited += replay.runtime_states_visited
        counters.events_emitted += replay.events_emitted
        counters.transposition_hits += replay.transposition_hits
        if (
            replay.simulation is not None
            and replay.simulation.succeeded
            and _placement_rails_connected(level, placement)
        ):
            original = placement
            capacity = (
                natural_capacity
                if active_limits.max_rails is None
                else min(natural_capacity, active_limits.max_rails)
            )
            if (
                active_options.retain_unoptimized_solution
                and placement_limit is None
                and len(placement.rails) < capacity
            ):
                padded = _pad_verified_placement(level, placement, capacity=capacity)
                if len(padded.rails) == capacity:
                    counters.placements_considered += 1
                    counters.maximum_rails_considered = max(
                        counters.maximum_rails_considered, len(padded.rails)
                    )
                    padded_replay = _replay_candidate(
                        level,
                        padded,
                        max_ticks=active_limits.max_ticks,
                        use_transposition_cache=active_options.transposition_cache,
                    )
                    counters.simulations += 1
                    counters.runtime_states_visited += padded_replay.runtime_states_visited
                    counters.events_emitted += padded_replay.events_emitted
                    counters.transposition_hits += padded_replay.transposition_hits
                    if (
                        padded_replay.simulation is not None
                        and padded_replay.simulation.succeeded
                        and _placement_rails_connected(level, padded)
                    ):
                        _notify_progress(
                            progress_observer, padded, CandidateOutcome.SUCCEEDED, counters
                        )
                        retain_verified(padded, padded_replay)
            if active_options.solution_optimization and active_options.retain_unoptimized_solution:
                _notify_progress(progress_observer, placement, CandidateOutcome.SUCCEEDED, counters)
                retain_verified(placement, replay)
            if active_options.solution_optimization:
                placement, replay = _optimize_verified_placement(
                    level,
                    placement,
                    replay,
                    max_ticks=active_limits.max_ticks,
                    use_transposition_cache=active_options.transposition_cache,
                    predicates=predicates,
                    counters=counters,
                    progress_observer=progress_observer,
                    stop_requested=stop_requested,
                    placement_limit=placement_limit,
                )
            if (
                placement != original
                or not active_options.retain_unoptimized_solution
                or not active_options.solution_optimization
            ):
                _notify_progress(progress_observer, placement, CandidateOutcome.SUCCEEDED, counters)
            retain_verified(placement, replay)
            if not find_all:
                return _result(
                    status=SolverStatus.SOLVED,
                    counters=counters,
                    started_at=started_at,
                    solutions=solutions,
                )
            continue
        _notify_progress(progress_observer, placement, CandidateOutcome.FAILED, counters)

    if _should_stop(stop_requested):
        status = SolverStatus.STOPPED
    elif solutions:
        status = SolverStatus.SOLVED
    elif active_options.constructive_search and not active_options.constructive_fallback:
        status = SolverStatus.LIMIT_REACHED
    else:
        status = SolverStatus.UNSOLVABLE
    if (
        status is not SolverStatus.STOPPED
        and active_limits.max_rails is not None
        and active_limits.max_rails < natural_capacity
    ):
        status = SolverStatus.LIMIT_REACHED
    return _result(
        status=status,
        counters=counters,
        started_at=started_at,
        solutions=solutions,
    )


def benchmark_search(
    level: Level,
    limits: SolverLimits | None = None,
) -> SearchBenchmark:
    """Compare unpruned and optimized frontier search under the same limits."""
    active_limits = limits or SolverLimits()
    baseline = solve(level, active_limits, SolverOptions.baseline())
    optimized = solve(level, active_limits, SolverOptions())
    return SearchBenchmark(baseline=baseline, optimized=optimized)


def _result(
    *,
    status: SolverStatus,
    counters: _SearchCounters,
    started_at: float,
    solutions: list[SolverSolution] | tuple[SolverSolution, ...] = (),
) -> SolverResult:
    """Create a result and retain the first solution in legacy fields."""
    frozen_solutions = tuple(solutions)
    first = frozen_solutions[0] if frozen_solutions else None
    return SolverResult(
        status=status,
        placement=None if first is None else first.placement,
        simulation=None if first is None else first.simulation,
        trace=() if first is None else first.trace,
        statistics=_statistics(counters, started_at),
        solutions=frozen_solutions,
    )


def _should_stop(predicate: SolverStopPredicate | None) -> bool:
    """Read a cooperative stop request without coupling search to threading."""
    return predicate is not None and predicate()


def _statistics(counters: _SearchCounters, started_at: float) -> SearchStats:
    """Freeze the counters and elapsed wall time for a public result."""
    return SearchStats(
        placements_considered=counters.placements_considered,
        simulations=counters.simulations,
        runtime_states_visited=counters.runtime_states_visited,
        events_emitted=counters.events_emitted,
        maximum_rails_considered=counters.maximum_rails_considered,
        partial_states_visited=counters.partial_states_visited,
        planning_states_visited=counters.planning_states_visited,
        connectivity_branches_pruned=counters.connectivity_branches_pruned,
        connectivity_placements_pruned=counters.connectivity_placements_pruned,
        forced_cells=counters.forced_cells,
        forced_placements_pruned=counters.forced_placements_pruned,
        custom_placements_pruned=counters.custom_placements_pruned,
        transposition_hits=counters.transposition_hits,
        elapsed_seconds=perf_counter() - started_at,
    )


def _notify_progress(
    observer: SolverProgressObserver | None,
    placement: RailPlacement,
    outcome: CandidateOutcome,
    counters: _SearchCounters,
    *,
    open_cells: tuple[CellCoord, ...] = (),
    target_rail_count: int | None = None,
) -> None:
    if observer is None:
        return
    observer(
        SolverProgress(
            placement=placement,
            outcome=outcome,
            placements_considered=counters.placements_considered,
            simulations=counters.simulations,
            partial_states_visited=counters.partial_states_visited,
            planning_states_visited=counters.planning_states_visited,
            branches_pruned=counters.connectivity_branches_pruned,
            open_cells=open_cells,
            target_rail_count=target_rail_count,
        )
    )


def _iter_optimized_candidates(
    level: Level,
    *,
    max_rails: int | None,
    options: SolverOptions,
    counters: _SearchCounters,
    progress_observer: SolverProgressObserver | None,
    stop_requested: SolverStopPredicate | None = None,
) -> Iterator[RailPlacement]:
    """Recursively extend the reachable rail frontier and report pruning."""
    kind_limits = _kind_limits(level)
    initial_cells = tuple(sorted(searchable_buildable_cells(level), key=_cell_key))
    capacity = _placement_capacity(level, cells=initial_cells, kind_limits=kind_limits)
    if max_rails is not None:
        capacity = min(capacity, max_rails)
    cells = tuple(
        sorted(
            searchable_buildable_cells(level, maximum_rails=capacity),
            key=_cell_key,
        )
    )
    capacity = min(capacity, len(cells))

    forced = (
        forced_placement_cells(level) & frozenset(cells)
        if options.forced_placements
        else frozenset()
    )
    minimum_rails = minimum_required_rails(level)
    counters.forced_cells = len(forced)

    for rail_count in range(capacity, minimum_rails - 1, -1):
        if _should_stop(stop_requested):
            return
        yield from _connected_placements_with_rail_count(
            level,
            rail_count=rail_count,
            kind_limits=kind_limits,
            forced_cells=forced,
            connectivity_pruning=options.connectivity_pruning,
            heuristic_ordering=options.heuristic_ordering,
            counters=counters,
            progress_observer=progress_observer,
            stop_requested=stop_requested,
        )


def _iter_constructive_candidates(
    level: Level,
    *,
    max_rails: int | None,
    options: SolverOptions,
    counters: _SearchCounters,
    progress_observer: SolverProgressObserver | None,
    stop_requested: SolverStopPredicate | None = None,
) -> Iterator[RailPlacement]:
    """Grow goal-connected networks and emit them once all actors can arrive."""
    kind_limits = _kind_limits(level)
    initial_cells = tuple(sorted(searchable_buildable_cells(level), key=_cell_key))
    capacity = _placement_capacity(level, cells=initial_cells, kind_limits=kind_limits)
    if max_rails is not None:
        capacity = min(capacity, max_rails)
    cells = tuple(
        sorted(
            searchable_buildable_cells(level, maximum_rails=capacity),
            key=_cell_key,
        )
    )
    capacity = min(capacity, len(cells))

    forced = (
        forced_placement_cells(level) & frozenset(cells)
        if options.forced_placements
        else frozenset()
    )
    counters.forced_cells = len(forced)
    yield from _connected_placements_with_rail_count(
        level,
        rail_count=capacity,
        kind_limits=kind_limits,
        forced_cells=forced,
        connectivity_pruning=options.connectivity_pruning,
        heuristic_ordering=options.heuristic_ordering,
        counters=counters,
        progress_observer=progress_observer,
        stop_requested=stop_requested,
        minimum_rails=minimum_required_rails(level),
        stop_when_connected=True,
    )


def _has_stateful_devices(level: Level) -> bool:
    """Return whether routes depend on shared state or required waiting."""
    return bool(level.stations or level.buttons or level.gates)


def _closed_gate_button_waypoints(level: Level) -> frozenset[CellCoord]:
    """Prefer routes that open closed gates before exploring other routes."""
    closed_channels = {gate.channel for gate in level.gates if gate.initial_state == "closed"}
    return frozenset(
        min(
            (button.cell for button in level.buttons if button.channel == channel),
            key=_cell_key,
        )
        for channel in closed_channels
        if any(button.channel == channel for button in level.buttons)
    )


def _iter_planned_then_constructive_candidates(
    level: Level,
    *,
    max_rails: int | None,
    max_ticks: int,
    options: SolverOptions,
    counters: _SearchCounters,
    progress_observer: SolverProgressObserver | None,
    stop_requested: SolverStopPredicate | None = None,
    continuation: PlanningContinuation | None = None,
) -> Iterator[RailPlacement]:
    """Choose route and joint searches from the level's stateful devices."""
    stateful = _has_stateful_devices(level)
    mode = options.search_mode
    if mode is not SolverSearchMode.JOINT:
        route_stop = stop_requested
        if mode is SolverSearchMode.AUTO and stateful:
            assert continuation is not None
            route_start = continuation.states_visited

            def route_budget_stop() -> bool:
                return _should_stop(stop_requested) or (
                    continuation.states_visited - route_start >= options.route_state_budget
                )

            route_stop = route_budget_stop

        preferred_waypoints = (
            _closed_gate_button_waypoints(level)
            if mode is SolverSearchMode.AUTO and stateful
            else frozenset()
        )
        if preferred_waypoints:
            assert continuation is not None
            preferred_start = continuation.states_visited
            preferred_budget = min(50_000, max(1, options.route_state_budget // 2))
            first_actor_id = next(iter(level.win_condition.arrival_order), level.actors[0].id)

            def preferred_stop() -> bool:
                return (
                    route_stop is not None and route_stop()
                ) or continuation.states_visited - preferred_start >= preferred_budget

            yield from _iter_planned_candidates(
                level,
                max_rails=max_rails,
                counters=counters,
                stop_requested=preferred_stop,
                continuation=continuation,
                preferred_waypoints_by_actor={first_actor_id: preferred_waypoints},
            )
        yield from _iter_planned_candidates(
            level,
            max_rails=max_rails,
            counters=counters,
            stop_requested=route_stop,
            continuation=continuation,
        )
    if _should_stop(stop_requested) or (continuation is not None and continuation.halted):
        return
    if mode is SolverSearchMode.JOINT or (mode is SolverSearchMode.AUTO and stateful):
        yield from _iter_joint_candidates(
            level,
            max_rails=max_rails,
            max_ticks=max_ticks,
            options=options,
            counters=counters,
            progress_observer=progress_observer,
            stop_requested=stop_requested,
            continuation=continuation,
        )
    if (
        _should_stop(stop_requested)
        or (continuation is not None and continuation.halted)
        or not options.constructive_fallback
    ):
        return
    yield from _iter_constructive_candidates(
        level,
        max_rails=max_rails,
        options=options,
        counters=counters,
        progress_observer=progress_observer,
        stop_requested=stop_requested,
    )


def _reachable_rail_cells(level: Level, placement: RailPlacement) -> frozenset[CellCoord]:
    """Follow physical rail ports and tunnel pairs from wagon starts."""
    ports_by_cell = {track.cell: frozenset(track.ports) for track in level.fixed_tracks}
    ports_by_cell.update(
        (switch.cell, frozenset((switch.entry_port, *switch.output_ports)))
        for switch in level.switches
    )
    ports_by_cell.update(
        (endpoint.cell, frozenset((endpoint.entry_port,))) for endpoint in level.tunnel_endpoints
    )
    ports_by_cell.update(
        (rail.cell, _rail_option_ports((rail.piece_kind, rail.orientation, rail.switch_output)))
        for rail in placement.rails
    )
    tunnel_peers = {
        endpoint.cell: other.cell
        for endpoint in level.tunnel_endpoints
        for other in level.tunnel_endpoints
        if endpoint.pair_id == other.pair_id and endpoint.id != other.id
    }
    queue = deque(actor.cell for actor in level.actors)
    reached = set(queue)
    while queue:
        cell = queue.popleft()
        neighbours = []
        peer = tunnel_peers.get(cell)
        if peer is not None:
            neighbours.append(peer)
        for port in ports_by_cell.get(cell, frozenset()):
            row_delta, col_delta = _PORT_OFFSETS[port]
            adjacent = CellCoord(row=cell.row + row_delta, col=cell.col + col_delta)
            if _opposite_port(port) in ports_by_cell.get(adjacent, frozenset()):
                neighbours.append(adjacent)
        for neighbour in neighbours:
            if neighbour not in reached:
                reached.add(neighbour)
                queue.append(neighbour)
    return frozenset(reached)


def _placement_rails_connected(level: Level, placement: RailPlacement) -> bool:
    """Reject unused rail islands disconnected from every wagon."""
    reached = _reachable_rail_cells(level, placement)
    return all(rail.cell in reached for rail in placement.rails)


def _pad_joint_placement(
    level: Level,
    placement: RailPlacement,
    *,
    capacity: int,
    valid_options: dict[CellCoord, tuple[_RailOption, ...]],
    kind_limits: dict[RailPieceKind, int | None],
) -> RailPlacement:
    """Extend a solution with rails connected to the wagon network."""
    rails = list(placement.rails)
    occupied = {rail.cell for rail in rails}
    used_by_kind = {kind: sum(rail.piece_kind is kind for rail in rails) for kind in kind_limits}
    while len(rails) < capacity:
        added = False
        for cell in sorted(valid_options, key=_cell_key):
            if cell in occupied:
                continue
            for piece_kind, orientation, switch_output in valid_options[cell]:
                limit = kind_limits[piece_kind]
                if limit is not None and used_by_kind[piece_kind] >= limit:
                    continue
                rail = PlacedRail(
                    cell=cell,
                    piece_kind=piece_kind,
                    orientation=orientation,
                    switch_output=switch_output,
                )
                trial = RailPlacement(level_id=level.id, rails=(*rails, rail))
                if cell not in _reachable_rail_cells(level, trial):
                    continue
                rails.append(rail)
                used_by_kind[piece_kind] += 1
                occupied.add(cell)
                added = True
                break
            if added:
                break
        if not added:
            break
    return RailPlacement(
        level_id=level.id,
        rails=tuple(sorted(rails, key=lambda rail: _cell_key(rail.cell))),
    )


def _pad_verified_placement(
    level: Level,
    placement: RailPlacement,
    *,
    capacity: int,
) -> RailPlacement:
    """Build a connected full-budget extension for a later replay."""
    kind_limits = _kind_limits(level)
    fixed_ports = _fixed_ports(level)
    all_options = _rail_options(kind_limits)
    valid_options = {
        cell: tuple(
            option
            for option in all_options
            if _rail_option_fits_level(
                cell,
                option,
                rail_capable_cells=level.rail_capable_cells,
                fixed_ports=fixed_ports,
            )
        )
        for cell in level.buildable_cells
    }
    return _pad_joint_placement(
        level,
        placement,
        capacity=capacity,
        valid_options=valid_options,
        kind_limits=kind_limits,
    )


def _extend_joint_board(board: CompiledBoard, rail: PlacedRail) -> CompiledBoard:
    """Extend the board fields used by simulation without rebuilding its graph."""
    pieces = tuple(
        sorted((*board.pieces, _compile_placed_rail(rail)), key=lambda piece: _cell_key(piece.cell))
    )
    switches = board.switches
    if rail.piece_kind is RailPieceKind.SWITCH:
        switches = (*switches, _compile_placed_switch(rail))
    return replace(board, pieces=pieces, switches=switches)


def _state_with_placed_switch(
    state: SimulationState,
    board: CompiledBoard,
    cell: CellCoord,
) -> SimulationState:
    """Add the new static switch without resetting existing device states."""
    switch = next((switch for switch in board.switches if switch.cell == cell), None)
    if switch is None:
        raise ValueError("placed switch is missing from compiled board")
    states = (
        *state.switch_states,
        SwitchState(switch_id=switch.id, selected_output=switch.initial_output),
    )
    return replace(
        state,
        switch_states=tuple(sorted(states, key=lambda value: value.switch_id)),
    )


def _iter_joint_candidates(
    level: Level,
    *,
    max_rails: int | None,
    max_ticks: int,
    options: SolverOptions,
    counters: _SearchCounters,
    progress_observer: SolverProgressObserver | None,
    stop_requested: SolverStopPredicate | None,
    continuation: PlanningContinuation | None,
) -> Iterator[RailPlacement]:
    """Lay rails on demand while all actors share one exact simulation state."""
    kind_limits = _kind_limits(level)
    initial_cells = tuple(sorted(searchable_buildable_cells(level), key=_cell_key))
    capacity = _placement_capacity(level, cells=initial_cells, kind_limits=kind_limits)
    if max_rails is not None:
        capacity = min(capacity, max_rails)
    buildable = searchable_buildable_cells(level, maximum_rails=capacity)
    capacity = min(capacity, len(buildable))
    forced = forced_placement_cells(level) & buildable if options.forced_placements else frozenset()
    fixed_ports = _fixed_ports(level)
    all_options = _rail_options(kind_limits)
    valid_options = {
        cell: tuple(
            option
            for option in all_options
            if _rail_option_fits_level(
                cell,
                option,
                rail_capable_cells=level.rail_capable_cells,
                fixed_ports=fixed_ports,
            )
        )
        for cell in buildable
    }
    actors = {actor.id: actor for actor in level.actors}
    requirements = {
        requirement.actor_id: requirement for requirement in level.win_condition.required_arrivals
    }
    station_targets = {
        station.id: CellCoord(
            row=station.cell.row + _PORT_OFFSETS[station.direction][0],
            col=station.cell.col + _PORT_OFFSETS[station.direction][1],
        )
        for station in level.stations
    }
    initial_placement = RailPlacement(level_id=level.id)
    initial_board = compile_board(level, initial_placement)
    stack: list[tuple[Iterator[_JointNode], _JointSignature | None]] = [
        (iter(((initial_placement, initial_state(level, initial_board), initial_board),)), None)
    ]
    active: set[_JointSignature] = set()
    seen: OrderedDict[_JointSignature, int] = OrderedDict()

    def extensions(
        placement: RailPlacement,
        state: SimulationState,
        board: CompiledBoard,
        target: CellCoord,
        entry: Port,
        actor_id: str,
    ) -> Iterator[tuple[RailPlacement, SimulationState, CompiledBoard]]:
        if target not in buildable or len(placement.rails) >= capacity:
            return
        occupied = {rail.cell for rail in placement.rails}
        if target in occupied:
            return
        actor = actors[actor_id]
        pending_stations = tuple(
            station_targets[station.id]
            for station in level.stations
            if station.number == actor.number and station.id not in state.visited_station_ids
        )
        requirement = requirements.get(actor_id)
        targets = pending_stations or (
            (requirement.target_cell,) if requirement is not None else ()
        )
        used_by_kind = {
            kind: sum(rail.piece_kind is kind for rail in placement.rails) for kind in kind_limits
        }

        def option_rank(option: _RailOption) -> tuple[int, int, int]:
            exits = (
                port
                for port in _PORT_OFFSETS
                if _rail_option_supports_transition(option, entry, port)
            )
            distances = (
                _manhattan(
                    CellCoord(
                        row=target.row + _PORT_OFFSETS[exit_port][0],
                        col=target.col + _PORT_OFFSETS[exit_port][1],
                    ),
                    waypoint,
                )
                for exit_port in exits
                for waypoint in targets
            )
            return (
                min(distances, default=0),
                len(_rail_option_ports(option)),
                _PIECE_KINDS.index(option[0]),
            )

        choices = tuple(
            option for option in valid_options[target] if entry in _rail_option_ports(option)
        )
        if options.heuristic_ordering:
            choices = tuple(sorted(choices, key=option_rank))
        for piece_kind, orientation, switch_output in choices:
            limit = kind_limits[piece_kind]
            if limit is not None and used_by_kind[piece_kind] >= limit:
                continue
            if len(placement.rails) + 1 + len(forced - occupied - {target}) > capacity:
                continue
            rail = PlacedRail(
                cell=target,
                piece_kind=piece_kind,
                orientation=orientation,
                switch_output=switch_output,
            )
            next_rails = tuple(
                sorted((*placement.rails, rail), key=lambda item: _cell_key(item.cell))
            )
            next_placement = RailPlacement(level_id=level.id, rails=next_rails)
            next_board = _extend_joint_board(board, rail)
            next_state = (
                _state_with_placed_switch(state, next_board, target)
                if piece_kind is RailPieceKind.SWITCH
                else state
            )
            counters.partial_states_visited += 1
            yield next_placement, next_state, next_board

    while stack:
        if _should_stop(stop_requested):
            return
        try:
            placement, state, board = next(stack[-1][0])
        except StopIteration:
            _, owner = stack.pop()
            if owner is not None:
                active.remove(owner)
            continue
        if continuation is not None:
            if not continuation.before_state():
                return
        else:
            counters.planning_states_visited += 1
        signature = (_placement_key(placement), _runtime_state_key(state))
        if signature in active:
            counters.transposition_hits += 1
            continue
        if options.transposition_cache:
            previous_tick = seen.get(signature)
            if previous_tick is not None and previous_tick <= state.tick:
                seen.move_to_end(signature)
                counters.transposition_hits += 1
                continue
            seen[signature] = state.tick
            seen.move_to_end(signature)
            if len(seen) > options.joint_cache_size:
                seen.popitem(last=False)
        active.add(signature)
        if counters.planning_states_visited % 256 == 1:
            _notify_progress(progress_observer, placement, CandidateOutcome.EXPLORING, counters)
        if state.status is SimulationStatus.SUCCESS:
            padded = _pad_joint_placement(
                level,
                placement,
                capacity=capacity,
                valid_options=valid_options,
                kind_limits=kind_limits,
            )
            if len(padded.rails) == capacity and padded != placement:
                yield padded
            yield placement
            active.remove(signature)
            continue
        if state.status is not SimulationStatus.RUNNING or state.tick >= max_ticks:
            active.remove(signature)
            continue
        result = step(state, board)
        if result.state.status is not SimulationStatus.FAILURE:
            stack.append((iter(((placement, result.state, board),)), signature))
            continue
        failure = result.state.failure
        if (
            failure is None
            or failure.reason is not FailureReason.DEAD_END
            or failure.target_cell is None
            or failure.exit_port is None
        ):
            active.remove(signature)
            continue
        stack.append(
            (
                extensions(
                    placement,
                    state,
                    board,
                    failure.target_cell,
                    _opposite_port(failure.exit_port),
                    failure.actor_ids[0],
                ),
                signature,
            )
        )


def _iter_planned_candidates(
    level: Level,
    *,
    max_rails: int | None,
    counters: _SearchCounters,
    stop_requested: SolverStopPredicate | None,
    continuation: PlanningContinuation | None,
    preferred_waypoints_by_actor: dict[str, frozenset[CellCoord]] | None = None,
) -> Iterator[RailPlacement]:
    """Assign rail pieces only after a full weighted terminal network exists."""
    kind_limits = _kind_limits(level)
    initial_cells = tuple(sorted(searchable_buildable_cells(level), key=_cell_key))
    capacity = _placement_capacity(level, cells=initial_cells, kind_limits=kind_limits)
    if max_rails is not None:
        capacity = min(capacity, max_rails)
    cells = tuple(
        sorted(
            searchable_buildable_cells(level, maximum_rails=capacity),
            key=_cell_key,
        )
    )
    buildable_cells = frozenset(cells)
    capacity = min(capacity, len(cells))
    fixed_ports = _fixed_ports(level)
    all_options = _rail_options(kind_limits)
    actor_ids = tuple(requirement.actor_id for requirement in level.win_condition.required_arrivals)
    priority_order = tuple(dict.fromkeys((*level.win_condition.arrival_order, *actor_ids)))
    actor_orders = (
        (priority_order, *(order for order in permutations(actor_ids) if order != priority_order))
        if len(actor_ids) <= 5
        else (priority_order, tuple(reversed(priority_order)))
    )
    seen_networks: set[tuple[tuple[int, int, str, str], ...]] = set()
    seen_placements: set[tuple[tuple[int, int, str, str, str], ...]] = set()

    @lru_cache(maxsize=None)
    def compatible_options(
        cell: CellCoord,
        required_transitions: frozenset[tuple[Port, Port]],
    ) -> tuple[_RailOption, ...]:
        required_ports = frozenset(
            port for transition in required_transitions for port in transition
        )
        return tuple(
            option
            for option in all_options
            if frozenset(_rail_option_ports(option)) == required_ports
            if _rail_option_fits_level(
                cell,
                option,
                rail_capable_cells=level.rail_capable_cells,
                fixed_ports=fixed_ports,
            )
            and all(
                _rail_option_supports_transition(option, entry_port, exit_port)
                for entry_port, exit_port in required_transitions
            )
        )

    def transition_compatible(
        cell: CellCoord,
        required_transitions: frozenset[tuple[Port, Port]],
    ) -> bool:
        return bool(compatible_options(cell, required_transitions))

    for actor_order in actor_orders:
        if _should_stop(stop_requested):
            return
        plans = iter_planned_route_transitions(
            level,
            actor_order,
            open_cells=buildable_cells,
            transition_compatible=transition_compatible,
            required_waypoints_by_actor=preferred_waypoints_by_actor,
            continuation=continuation,
            stop_requested=stop_requested,
            rail_capacity=capacity,
        )
        for planned, arrival_steps in plans:
            if _should_stop(stop_requested):
                return
            steps_by_actor = dict(arrival_steps)
            ordered_steps = tuple(
                steps_by_actor[actor_id] for actor_id in level.win_condition.arrival_order
            )
            # Static route lengths predict arrival order only when devices
            # cannot hold an actor or change its path. Replay checks timing.
            if not (level.buttons or level.gates or level.stations) and any(
                earlier >= later
                for earlier, later in zip(ordered_steps, ordered_steps[1:], strict=False)
            ):
                continue
            network_signature = tuple(
                (cell.row, cell.col, entry.value, exit_port.value)
                for cell, entry, exit_port in planned
            )
            if network_signature in seen_networks:
                continue
            seen_networks.add(network_signature)
            requirements_by_cell: dict[CellCoord, set[tuple[Port, Port]]] = {}
            for cell, entry_port, exit_port in planned:
                requirements_by_cell.setdefault(cell, set()).add((entry_port, exit_port))
            if (
                len(requirements_by_cell) > capacity
                or not set(requirements_by_cell) <= buildable_cells
            ):
                continue

            options_by_cell = {
                cell: compatible_options(cell, frozenset(required_transitions))
                for cell, required_transitions in requirements_by_cell.items()
            }
            ordered_cells = tuple(
                sorted(
                    requirements_by_cell,
                    key=lambda cell: (len(options_by_cell[cell]), *_cell_key(cell)),
                )
            )
            rails: list[PlacedRail] = []
            used_by_kind: dict[RailPieceKind, int] = {}

            def assign(index: int) -> Iterator[RailPlacement]:
                if _should_stop(stop_requested):
                    return
                if index == len(ordered_cells):
                    ordered_rails = tuple(sorted(rails, key=lambda rail: _cell_key(rail.cell)))
                    signature = tuple(
                        (
                            rail.cell.row,
                            rail.cell.col,
                            rail.piece_kind.value,
                            rail.orientation.value,
                            rail.switch_output.value if rail.switch_output is not None else "",
                        )
                        for rail in ordered_rails
                    )
                    if signature in seen_placements:
                        return
                    seen_placements.add(signature)
                    counters.partial_states_visited += 1
                    yield RailPlacement(level_id=level.id, rails=ordered_rails)
                    return

                cell = ordered_cells[index]
                for piece_kind, orientation, switch_output in options_by_cell[cell]:
                    limit = kind_limits.get(piece_kind)
                    if limit is not None and used_by_kind.get(piece_kind, 0) >= limit:
                        continue
                    rails.append(
                        PlacedRail(
                            cell=cell,
                            piece_kind=piece_kind,
                            orientation=orientation,
                            switch_output=switch_output,
                        )
                    )
                    used_by_kind[piece_kind] = used_by_kind.get(piece_kind, 0) + 1
                    yield from assign(index + 1)
                    used_by_kind[piece_kind] -= 1
                    if used_by_kind[piece_kind] == 0:
                        del used_by_kind[piece_kind]
                    rails.pop()

            yield from assign(0)


def _rail_option_supports_transition(
    option: _RailOption,
    entry_port: Port,
    exit_port: Port,
) -> bool:
    """Return whether one rail option supports a directed planned movement."""
    piece_kind, orientation, switch_output = option
    if piece_kind is RailPieceKind.SWITCH:
        assert switch_output is not None
        return (entry_port, exit_port) in {
            (orientation, switch_output),
            (switch_output, orientation),
            (_opposite_port(switch_output), switch_output),
        }
    return any(
        (entry_port, exit_port)
        in {
            (transition.entry_port, transition.exit_port),
            (transition.exit_port, transition.entry_port),
        }
        for transition in rail_piece_transitions(piece_kind, orientation, switch_output)
    )


def _rail_options(
    kind_limits: dict[RailPieceKind, int | None],
) -> tuple[_RailOption, ...]:
    """Return canonical shape/orientation pairs allowed by the inventory."""
    return tuple(
        (piece_kind, orientation, switch_output)
        for piece_kind in _PIECE_KINDS
        if piece_kind in kind_limits
        for orientation in _ORIENTATIONS[piece_kind]
        for switch_output in _switch_output_options(piece_kind, orientation)
    )


def _switch_output_options(
    piece_kind: RailPieceKind,
    orientation: Port,
) -> tuple[Port | None, ...]:
    """Return the two selected outputs of a switch or one empty variant."""
    if piece_kind is RailPieceKind.SWITCH:
        return _SWITCH_OUTPUTS[orientation]
    return (None,)


def _rail_option_fits_level(
    cell: CellCoord,
    option: _RailOption,
    *,
    rail_capable_cells: frozenset[CellCoord],
    fixed_ports: dict[CellCoord, frozenset[Port]],
) -> bool:
    """Reject ports facing blocked cells or closed sides of fixed topology."""
    for port in _rail_option_ports(option):
        neighbour = CellCoord(
            row=cell.row + _PORT_OFFSETS[port][0],
            col=cell.col + _PORT_OFFSETS[port][1],
        )
        if neighbour not in rail_capable_cells:
            return False
        accepted_ports = fixed_ports.get(neighbour)
        if accepted_ports is not None and _opposite_port(port) not in accepted_ports:
            return False
    return True


def _fixed_ports(level: Level) -> dict[CellCoord, frozenset[Port]]:
    """Return the existing connectable sides of immutable board topology."""
    ports: dict[CellCoord, set[Port]] = {}
    for track in level.fixed_tracks:
        ports.setdefault(track.cell, set()).update(track.ports)
    for switch in level.switches:
        ports.setdefault(switch.cell, set()).update((switch.entry_port, *switch.output_ports))
    for endpoint in level.tunnel_endpoints:
        ports.setdefault(endpoint.cell, set()).update((endpoint.entry_port, endpoint.exit_port))
    return {cell: frozenset(cell_ports) for cell, cell_ports in ports.items()}


def _rail_option_ports(option: _RailOption) -> frozenset[Port]:
    """Return every cell-edge port exposed by one rail option."""
    piece_kind, orientation, switch_output = option
    return frozenset(
        port
        for transition in rail_piece_transitions(piece_kind, orientation, switch_output)
        for port in (transition.entry_port, transition.exit_port)
    )


def _heuristic_cell_key(level: Level, cell: CellCoord) -> tuple[int, int, int, int]:
    """Prefer cells near a shortest actor-to-arrival corridor."""
    actors = {actor.id: actor for actor in level.actors}
    scores = [
        _manhattan(actors[requirement.actor_id].cell, cell)
        + _manhattan(cell, requirement.target_cell)
        - _manhattan(actors[requirement.actor_id].cell, requirement.target_cell)
        for requirement in level.win_condition.required_arrivals
    ]
    distance_from_actor = min(_manhattan(actor.cell, cell) for actor in level.actors)
    return min(scores, default=0), distance_from_actor, cell.row, cell.col


def _manhattan(first: CellCoord, second: CellCoord) -> int:
    return abs(first.row - second.row) + abs(first.col - second.col)


def _opposite_port(port: Port) -> Port:
    return {
        Port.NORTH: Port.SOUTH,
        Port.EAST: Port.WEST,
        Port.SOUTH: Port.NORTH,
        Port.WEST: Port.EAST,
    }[port]


def _replay_candidate(
    level: Level,
    placement: RailPlacement,
    *,
    max_ticks: int,
    use_transposition_cache: bool,
) -> _ReplaySummary:
    """Replay one candidate, stopping exact deterministic runtime cycles."""
    if not use_transposition_cache:
        simulation = simulate(level, placement, SimulationOptions(max_ticks=max_ticks))
        return _ReplaySummary(
            simulation=simulation if simulation.succeeded else None,
            runtime_states_visited=simulation.final_state.tick + 1,
            events_emitted=len(simulation.events),
        )

    board = compile_board(level, placement)
    state = initial_state(level, board)
    events: list[SimulationEvent] = []
    visited = {_runtime_state_key(state)}
    runtime_states_visited = 1
    while state.status is SimulationStatus.RUNNING and state.tick < max_ticks:
        step_result = step(state, board)
        state = step_result.state
        events.extend(step_result.events)
        runtime_states_visited += 1
        if state.status is not SimulationStatus.RUNNING:
            break
        key = _runtime_state_key(state)
        if key in visited:
            return _ReplaySummary(
                simulation=None,
                runtime_states_visited=runtime_states_visited,
                events_emitted=len(events),
                transposition_hits=1,
            )
        visited.add(key)

    if state.status is SimulationStatus.SUCCESS:
        simulation = SimulationResult(final_state=state, events=tuple(events))
        return _ReplaySummary(
            simulation=simulation,
            runtime_states_visited=runtime_states_visited,
            events_emitted=len(events),
        )
    step_limit_event = 1 if state.status is SimulationStatus.RUNNING else 0
    return _ReplaySummary(
        simulation=None,
        runtime_states_visited=runtime_states_visited,
        events_emitted=len(events) + step_limit_event,
    )


def _optimize_verified_placement(
    level: Level,
    placement: RailPlacement,
    replay: _ReplaySummary,
    *,
    max_ticks: int,
    use_transposition_cache: bool,
    predicates: tuple[PruningPredicate, ...],
    counters: _SearchCounters,
    progress_observer: SolverProgressObserver | None,
    stop_requested: SolverStopPredicate | None,
    placement_limit: int | None,
) -> tuple[RailPlacement, _ReplaySummary]:
    """Greedily remove rails while preserving simulator-verified success."""
    best = placement
    best_replay = replay
    minimum_rails = minimum_required_rails(level)
    forced_pruner = ForcedPlacementPruner.for_level(level)

    while len(best.rails) > minimum_rails:
        improved = False
        removal_order = sorted(
            best.rails,
            key=lambda rail: _heuristic_cell_key(level, rail.cell),
            reverse=True,
        )
        for removed in removal_order:
            if _should_stop(stop_requested):
                return best, best_replay
            if placement_limit is not None and counters.placements_considered >= placement_limit:
                return best, best_replay

            trial = RailPlacement(
                level_id=level.id,
                rails=tuple(rail for rail in best.rails if rail != removed),
            )
            counters.placements_considered += 1
            if forced_pruner.should_prune(level, trial):
                counters.forced_placements_pruned += 1
                _notify_progress(
                    progress_observer,
                    trial,
                    CandidateOutcome.PRUNED,
                    counters,
                )
                continue
            if not _placement_rails_connected(level, trial) or not arrivals_are_reachable(
                level, trial
            ):
                counters.connectivity_placements_pruned += 1
                _notify_progress(
                    progress_observer,
                    trial,
                    CandidateOutcome.PRUNED,
                    counters,
                )
                continue
            if any(predicate.should_prune(level, trial) for predicate in predicates):
                counters.custom_placements_pruned += 1
                _notify_progress(
                    progress_observer,
                    trial,
                    CandidateOutcome.PRUNED,
                    counters,
                )
                continue

            trial_replay = _replay_candidate(
                level,
                trial,
                max_ticks=max_ticks,
                use_transposition_cache=use_transposition_cache,
            )
            counters.simulations += 1
            counters.runtime_states_visited += trial_replay.runtime_states_visited
            counters.events_emitted += trial_replay.events_emitted
            counters.transposition_hits += trial_replay.transposition_hits
            if trial_replay.simulation is None or not trial_replay.simulation.succeeded:
                _notify_progress(
                    progress_observer,
                    trial,
                    CandidateOutcome.FAILED,
                    counters,
                )
                continue

            best = trial
            best_replay = trial_replay
            improved = True
            _notify_progress(
                progress_observer,
                best,
                CandidateOutcome.SUCCEEDED,
                counters,
            )
            break
        if not improved:
            break
    return best, best_replay


def _placement_key(placement: RailPlacement) -> tuple[tuple[int, int, str, str, str], ...]:
    """Identify a placement independently of rail declaration order."""
    return tuple(
        sorted(
            (
                rail.cell.row,
                rail.cell.col,
                rail.piece_kind.value,
                rail.orientation.value,
                rail.switch_output.value if rail.switch_output is not None else "",
            )
            for rail in placement.rails
        )
    )


def _runtime_state_key(state: SimulationState) -> tuple[object, ...]:
    """Exclude tick and event numbering while retaining every semantic value."""
    return (
        tuple(
            (
                actor.actor_id,
                actor.cell.row,
                actor.cell.col,
                actor.direction,
                actor.status,
                actor.locked_switch_exit,
            )
            for actor in state.actors
        ),
        state.arrived_actor_ids,
        state.station_wait_actor_ids,
        state.station_waited_once_actor_ids,
        state.visited_station_ids,
        tuple((switch.switch_id, switch.selected_output) for switch in state.switch_states),
        tuple((gate.gate_id, gate.status) for gate in state.gate_states),
    )


def _connected_placements_with_rail_count(
    level: Level,
    *,
    rail_count: int,
    kind_limits: dict[RailPieceKind, int | None],
    forced_cells: frozenset[CellCoord] = frozenset(),
    connectivity_pruning: bool = False,
    heuristic_ordering: bool = False,
    counters: _SearchCounters | None = None,
    progress_observer: SolverProgressObserver | None = None,
    stop_requested: SolverStopPredicate | None = None,
    minimum_rails: int = 0,
    stop_when_connected: bool = False,
) -> Iterator[RailPlacement]:
    """Recursively build a rail network from actor or goal frontiers."""
    rails: list[PlacedRail] = []
    used_by_kind: dict[RailPieceKind, int] = {}
    seen: set[tuple[tuple[int, int, str, str, str], ...]] = set()
    all_buildable_cells = frozenset(level.buildable_cells)
    buildable_cells = searchable_buildable_cells(level, maximum_rails=rail_count)
    rail_capable_cells = level.rail_capable_cells - (all_buildable_cells - buildable_cells)
    fixed_ports = _fixed_ports(level)
    all_options = _rail_options(kind_limits)
    completion_costs: dict[frozenset[CellCoord], int] = {}

    def visit() -> Iterator[RailPlacement]:
        if _should_stop(stop_requested):
            return
        ordered_rails = tuple(sorted(rails, key=lambda rail: _cell_key(rail.cell)))
        signature = tuple(
            (
                rail.cell.row,
                rail.cell.col,
                rail.piece_kind.value,
                rail.orientation.value,
                rail.switch_output.value if rail.switch_output is not None else "",
            )
            for rail in ordered_rails
        )
        if signature in seen:
            return
        seen.add(signature)
        if counters is not None:
            counters.partial_states_visited += 1

        partial = RailPlacement(level_id=level.id, rails=ordered_rails)
        remaining = rail_count - len(rails)
        occupied = frozenset(rail.cell for rail in rails)
        missing_forced = forced_cells - occupied
        unoccupied = buildable_cells - occupied
        if not remaining:
            frontier = ()
        elif stop_when_connected:
            frontier = tuple(
                item
                for item in reachable_goal_frontier(level, partial)
                if item[0] in buildable_cells
            )
        else:
            frontier = tuple(
                item
                for item in reachable_build_frontier(level, partial)
                if item[0] in buildable_cells
            )
        frontier_cells = tuple(dict.fromkeys(cell for cell, _port in frontier))
        target_rail_count = None if stop_when_connected else rail_count
        if counters is not None:
            _notify_progress(
                progress_observer,
                partial,
                CandidateOutcome.EXPLORING,
                counters,
                open_cells=frontier_cells,
                target_rail_count=target_rail_count,
            )

        if len(missing_forced) > remaining:
            _report_pruned_branch(partial, frontier_cells)
            return
        if stop_when_connected:
            additional_rails = completion_costs.get(occupied)
            if additional_rails is None:
                additional_rails = minimum_additional_rails(level, occupied)
                completion_costs[occupied] = additional_rails
            if additional_rails > remaining:
                _report_pruned_branch(partial, frontier_cells)
                return
        open_cells = unoccupied if remaining else frozenset()
        if connectivity_pruning and not arrivals_are_reachable(
            level,
            partial,
            open_cells=open_cells,
        ):
            _report_pruned_branch(partial, frontier_cells)
            return
        if (
            stop_when_connected
            and len(rails) >= minimum_rails
            and not missing_forced
            and arrivals_are_reachable(level, partial)
        ):
            yield partial
            return
        if remaining == 0:
            if not stop_when_connected:
                yield partial
            return
        if not frontier:
            _report_pruned_branch(partial, ())
            return

        entries_by_cell: dict[CellCoord, set[Port]] = {}
        for cell, entry_port in frontier:
            entries_by_cell.setdefault(cell, set()).add(entry_port)
        frontier_order = tuple(entries_by_cell)
        if heuristic_ordering:
            frontier_order = tuple(
                sorted(
                    frontier_order,
                    key=lambda cell: (
                        int(cell not in missing_forced),
                        *_heuristic_cell_key(level, cell),
                    ),
                )
            )

        extended = False
        for cell in frontier_order:
            if _should_stop(stop_requested):
                return
            entry_ports = entries_by_cell[cell]
            for option in all_options:
                if _should_stop(stop_requested):
                    return
                piece_kind, orientation, switch_output = option
                if not (_rail_option_ports(option) & entry_ports):
                    continue
                if not _rail_option_fits_level(
                    cell,
                    option,
                    rail_capable_cells=rail_capable_cells,
                    fixed_ports=fixed_ports,
                ):
                    continue
                limit = kind_limits.get(piece_kind)
                if limit is not None and used_by_kind.get(piece_kind, 0) >= limit:
                    continue
                extended = True
                rails.append(
                    PlacedRail(
                        cell=cell,
                        piece_kind=piece_kind,
                        orientation=orientation,
                        switch_output=switch_output,
                    )
                )
                used_by_kind[piece_kind] = used_by_kind.get(piece_kind, 0) + 1
                yield from visit()
                used_by_kind[piece_kind] -= 1
                if used_by_kind[piece_kind] == 0:
                    del used_by_kind[piece_kind]
                rails.pop()
        if not extended:
            _report_pruned_branch(partial, frontier_cells)

    def _report_pruned_branch(
        partial: RailPlacement,
        frontier_cells: tuple[CellCoord, ...],
    ) -> None:
        if counters is None:
            return
        counters.connectivity_branches_pruned += 1
        _notify_progress(
            progress_observer,
            partial,
            CandidateOutcome.BRANCH_PRUNED,
            counters,
            open_cells=frontier_cells,
            target_rail_count=None if stop_when_connected else rail_count,
        )

    yield from visit()


def _kind_limits(level: Level) -> dict[RailPieceKind, int | None]:
    """Return the usable inventory count for each supported piece kind."""
    if not level.rail_inventory.piece_counts:
        return {piece_kind: None for piece_kind in _PIECE_KINDS}

    counts_by_name = {
        piece_count.piece_kind: piece_count.count
        for piece_count in level.rail_inventory.piece_counts
    }
    return {
        piece_kind: counts_by_name[piece_kind.value]
        for piece_kind in _PIECE_KINDS
        if piece_kind.value in counts_by_name
    }


def _placement_capacity(
    level: Level,
    *,
    cells: tuple[CellCoord, ...],
    kind_limits: dict[RailPieceKind, int | None],
) -> int:
    """Return the largest legal number of rails before caller-specific bounds."""
    if not kind_limits:
        return 0
    capacity = len(cells)
    if level.rail_inventory.total_budget is not None:
        capacity = min(capacity, level.rail_inventory.total_budget)
    finite_kind_limits = tuple(limit for limit in kind_limits.values() if limit is not None)
    if finite_kind_limits:
        capacity = min(capacity, sum(finite_kind_limits))
    return capacity


def _cell_key(cell: CellCoord) -> tuple[int, int]:
    """Return the stable row-major sort key for a buildable cell."""
    return cell.row, cell.col


__all__ = [
    "CandidateOutcome",
    "ConnectivityPruner",
    "ForcedPlacementPruner",
    "PruningPredicate",
    "SearchBenchmark",
    "SearchStats",
    "SolverLimits",
    "SolverOptions",
    "SolverProgress",
    "SolverProgressObserver",
    "SolverResult",
    "SolverSearchMode",
    "SolverSolution",
    "SolverSolutionObserver",
    "SolverStatistics",
    "SolverStopPredicate",
    "SolverStatus",
    "benchmark_search",
    "iter_placement_candidates",
    "searchable_buildable_cells",
    "solve",
]
