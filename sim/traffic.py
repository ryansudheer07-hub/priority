"""Simulated traffic: rush hour, random jams, floods and road closures.

Every road has a congestion factor c >= 1, and its travel time is
``base_time_s * c``. A closed or flooded road has an infinite travel time.

Thread safety (snapshot swap, the same idea as closed roads in RoadGraph): all
changing traffic data lives in one frozen ``_Snapshot``. Writers build a new
snapshot under ``_write_lock`` and swap it in with one assignment. Readers (the
route searches in request threads) read the current snapshot once and need no
lock. We chose this over a lock for readers because reads happen thousands of
times per search and writes only once per tick.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

import numpy as np

from core.vehicles import EdgeLike
from sim.road_graph import EdgeId, RoadGraph

SECONDS_PER_HOUR = 3600.0
SECONDS_PER_DAY = 24 * SECONDS_PER_HOUR

# Morning and evening rush hours, as (start hour, end hour) of the simulated day.
DEFAULT_PEAK_HOURS: tuple[tuple[float, float], ...] = ((8.0, 10.0), (17.0, 20.0))


def is_peak(now_s: float, peak_hours: tuple[tuple[float, float], ...]) -> bool:
    """Return True if simulation time ``now_s`` falls in a rush hour.

    Simulation time 0 is midnight of day 1, so the hour of the day repeats every
    86,400 seconds.
    """
    hour_of_day = (now_s % SECONDS_PER_DAY) / SECONDS_PER_HOUR
    return any(start <= hour_of_day < end for start, end in peak_hours)


def check_peak_hours(peak_hours: tuple[tuple[float, float], ...]) -> None:
    """Raise ValueError unless every rush hour has 0 <= start < end <= 24."""
    for start, end in peak_hours:
        if not 0.0 <= start < end <= 24.0:
            raise ValueError(f"rush hour ({start}, {end}) must have 0 <= start < end <= 24")


def traffic_rng(seed: int) -> np.random.Generator:
    """Return the seeded random stream for traffic jams.

    IncidentGenerator uses children 0 and 1 of the seed; traffic takes child
    2, so jams never copy the incident arrivals.
    """
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))


def _check_range(name: str, low: float, high: float, minimum: float) -> None:
    """Raise ValueError unless minimum <= low <= high and both are finite."""
    if not (math.isfinite(high) and minimum <= low <= high):
        raise ValueError(f"{name} must be a finite range with {minimum} <= low <= high")


@dataclass(frozen=True)
class TrafficConfig:
    """Settings of the traffic model; all have sensible defaults."""

    peak_hours: tuple[tuple[float, float], ...] = DEFAULT_PEAK_HOURS
    peak_factor: float = 1.8  # all roads take 80% longer in rush hour
    jams_per_hour: float = 2.0  # average number of new random jams per simulated hour
    jam_factor_range: tuple[float, float] = (3.0, 5.0)
    jam_duration_range_s: tuple[float, float] = (600.0, 1200.0)  # 10 to 20 minutes

    def __post_init__(self) -> None:
        """Reject impossible settings."""
        check_peak_hours(self.peak_hours)
        if not (math.isfinite(self.peak_factor) and self.peak_factor >= 1.0):
            raise ValueError("peak_factor must be 1 or more")
        if not (math.isfinite(self.jams_per_hour) and self.jams_per_hour >= 0.0):
            raise ValueError("jams_per_hour must be zero or more")
        _check_range("jam_factor_range", *self.jam_factor_range, minimum=1.0)
        _check_range("jam_duration_range_s", *self.jam_duration_range_s, minimum=1e-9)


@dataclass(frozen=True)
class _Snapshot:
    """All traffic data at one moment. Never changed after it is published."""

    now_s: float = 0.0
    rush_factor: float = 1.0
    jams: dict[EdgeId, tuple[float, float]] = field(default_factory=dict)  # (factor, end)
    floods: dict[EdgeId, float] = field(default_factory=dict)  # end time


class TrafficModel:
    """Congestion for every road, changing with simulated time."""

    def __init__(
        self,
        graph: RoadGraph,
        rng: np.random.Generator,
        config: TrafficConfig | None = None,
    ) -> None:
        """Create free-flowing traffic at simulation time 0.

        ``rng`` must be a seeded generator: the same seed gives the same jams.
        """
        self.graph = graph
        self.config = config or TrafficConfig()
        self._rng = rng
        self._edge_ids = graph.edge_ids()  # fixed order, so random picks repeat
        self._snapshot = _Snapshot()
        self._write_lock = threading.Lock()

    @property
    def now_s(self) -> float:
        """Simulation time of the last update."""
        return self._snapshot.now_s

    def congestion_factor(self, edge: EdgeLike) -> float:
        """Return the factor for ``edge``: 1.0 free flow, infinity if flooded.

        A jam and rush hour do not multiply; the slower of the two counts.
        """
        snapshot = self._snapshot  # read once, so all values below match
        edge_id = (edge.u, edge.v, edge.key)
        if edge_id in snapshot.floods:
            return math.inf
        jam_factor = snapshot.jams.get(edge_id, (1.0, 0.0))[0]
        return max(snapshot.rush_factor, jam_factor)

    def edge_time(self, edge: EdgeLike) -> float:
        """Return the travel time of ``edge`` now (so vehicles can drive on it)."""
        return self.graph.edge_time(edge, self)

    def update(self, now_s: float) -> None:
        """Move traffic forward to ``now_s``: rush hour, new jams, ended jams and floods.

        New random jams follow a Poisson process: the number starting during
        the step has mean ``jams_per_hour`` x step length in hours.
        """
        with self._write_lock:
            old = self._snapshot
            if now_s < old.now_s:
                raise ValueError("simulation time cannot go backwards")
            jams = {e: jam for e, jam in old.jams.items() if jam[1] > now_s}
            floods = {e: end for e, end in old.floods.items() if end > now_s}

            expected = self.config.jams_per_hour * (now_s - old.now_s) / SECONDS_PER_HOUR
            if self._edge_ids:
                for _ in range(int(self._rng.poisson(expected))):
                    edge_id = self._edge_ids[int(self._rng.integers(len(self._edge_ids)))]
                    factor = float(self._rng.uniform(*self.config.jam_factor_range))
                    duration = float(self._rng.uniform(*self.config.jam_duration_range_s))
                    jams[edge_id] = (factor, now_s + duration)

            peak = is_peak(now_s, self.config.peak_hours)
            self._snapshot = _Snapshot(
                now_s=now_s,
                rush_factor=self.config.peak_factor if peak else 1.0,
                jams=jams,
                floods=floods,
            )

    def add_jam(self, u: int, v: int, key: int, factor: float, duration_s: float) -> None:
        """Jam one road from now for ``duration_s`` seconds (replaces an older jam)."""
        if not (math.isfinite(factor) and factor >= 1.0):
            raise ValueError("jam factor must be 1 or more")
        self._check_duration("jam", duration_s)
        edge_id = self._existing_edge(u, v, key)
        with self._write_lock:
            old = self._snapshot
            jams = {**old.jams, edge_id: (factor, old.now_s + duration_s)}
            self._snapshot = _Snapshot(old.now_s, old.rush_factor, jams, old.floods)

    def flood_edge(self, u: int, v: int, key: int, duration_s: float) -> None:
        """Make one road impassable for ``duration_s`` seconds; it then reopens."""
        self._check_duration("flood", duration_s)
        edge_id = self._existing_edge(u, v, key)
        with self._write_lock:
            old = self._snapshot
            floods = {**old.floods, edge_id: old.now_s + duration_s}
            self._snapshot = _Snapshot(old.now_s, old.rush_factor, old.jams, floods)

    def close_edge(self, u: int, v: int, key: int = 0) -> None:
        """Close a road until it is reopened by hand (stored in the graph)."""
        self.graph.close_edge(u, v, key)

    def reopen_edge(self, u: int, v: int, key: int = 0) -> None:
        """Reopen a road closed with ``close_edge``."""
        self.graph.reopen_edge(u, v, key)

    @staticmethod
    def _check_duration(what: str, duration_s: float) -> None:
        """Raise ValueError unless the duration is a positive, finite number."""
        if not (math.isfinite(duration_s) and duration_s > 0):
            raise ValueError(f"{what} duration must be a positive number of seconds")

    def _existing_edge(self, u: int, v: int, key: int) -> EdgeId:
        """Return the edge id, or raise ValueError if there is no such road."""
        if not self.graph.has_edge(u, v, key):
            raise ValueError(f"no edge {(u, v, key)}")
        return (u, v, key)
