"""Tests for sim/traffic.py."""

import math
from typing import Any

import numpy as np
import pytest

from core.incident import Incident, IncidentType
from core.vehicles import Ambulance
from sim.road_graph import RoadGraph
from sim.routing import astar
from sim.traffic import TrafficConfig, TrafficModel
from tests.fixtures.graphs import diamond, random_city

HOUR = 3600.0
DAY = 24 * HOUR
NO_RANDOM_JAMS = TrafficConfig(jams_per_hour=0.0)


def model(config: TrafficConfig = NO_RANDOM_JAMS, seed: int = 1) -> TrafficModel:
    return TrafficModel(diamond().to_road_graph(), np.random.default_rng(seed), config)


def edge_1_to_2() -> Any:
    return diamond().edges[0]


def factor_at(traffic: TrafficModel, now_s: float) -> float:
    traffic.update(now_s)
    return traffic.congestion_factor(edge_1_to_2())


# ------------------------------------------------------------ rush hour


def test_free_flow_before_the_first_update() -> None:
    assert model().congestion_factor(edge_1_to_2()) == 1.0


@pytest.mark.parametrize(
    ("clock", "expected"),
    [
        ("03:00", 1.0),
        ("07:59", 1.0),
        ("08:00", 1.8),
        ("09:59", 1.8),
        ("10:00", 1.0),
        ("16:59", 1.0),
        ("17:00", 1.8),
        ("19:59", 1.8),
        ("20:00", 1.0),
    ],
)
def test_rush_hour_curve(clock: str, expected: float) -> None:
    hours, minutes = (int(part) for part in clock.split(":"))
    assert factor_at(model(), hours * HOUR + minutes * 60) == expected


def test_rush_hour_repeats_every_day() -> None:
    assert factor_at(model(), 2 * DAY + 8.5 * HOUR) == 1.8


def test_rush_hour_is_configurable() -> None:
    config = TrafficConfig(jams_per_hour=0.0, peak_hours=((6.0, 7.0),), peak_factor=1.5)
    traffic = model(config)
    assert factor_at(traffic, 6.5 * HOUR) == 1.5
    assert factor_at(traffic, 8.5 * HOUR) == 1.0


# ------------------------------------------------------------ jams and floods


def test_manual_jam_lasts_for_its_duration() -> None:
    traffic = model()
    traffic.update(3 * HOUR)
    traffic.add_jam(1, 2, 0, factor=4.0, duration_s=600.0)
    assert traffic.congestion_factor(edge_1_to_2()) == 4.0
    assert traffic.congestion_factor(diamond().edges[1]) == 1.0
    assert factor_at(traffic, 3 * HOUR + 599) == 4.0
    assert factor_at(traffic, 3 * HOUR + 600) == 1.0


def test_jam_and_rush_hour_do_not_multiply() -> None:
    """The slower of the two wins: a jam of 4 in rush hour is still 4."""
    traffic = model()
    traffic.update(8 * HOUR)
    traffic.add_jam(1, 2, 0, factor=4.0, duration_s=600.0)
    assert traffic.congestion_factor(edge_1_to_2()) == 4.0
    traffic.add_jam(1, 3, 0, factor=1.2, duration_s=600.0)
    assert traffic.congestion_factor(diamond().edges[2]) == 1.8


def test_new_jam_on_the_same_road_replaces_the_old_one() -> None:
    traffic = model()
    traffic.add_jam(1, 2, 0, factor=4.0, duration_s=600.0)
    traffic.add_jam(1, 2, 0, factor=3.0, duration_s=60.0)
    assert factor_at(traffic, 30.0) == 3.0
    assert factor_at(traffic, 61.0) == 1.0


def test_flooded_road_is_impassable_and_dries_up_by_itself() -> None:
    traffic = model()
    traffic.update(2 * HOUR)
    traffic.flood_edge(1, 2, 0, duration_s=HOUR)
    assert traffic.edge_time(edge_1_to_2()) == math.inf
    assert astar(traffic.graph, 1, 4, traffic).nodes == (1, 3, 4)
    traffic.update(3 * HOUR - 1)
    assert traffic.edge_time(edge_1_to_2()) == math.inf
    traffic.update(3 * HOUR)
    assert traffic.edge_time(edge_1_to_2()) == 30.0


def test_closing_a_road_goes_through_the_graph_and_does_not_expire() -> None:
    traffic = model()
    traffic.close_edge(1, 2)
    assert traffic.graph.neighbours(1) == [diamond().edges[2]]
    traffic.update(10 * DAY)
    assert traffic.edge_time(edge_1_to_2()) == math.inf
    traffic.reopen_edge(1, 2)
    assert traffic.edge_time(edge_1_to_2()) == 30.0


def test_edge_time_uses_traffic() -> None:
    traffic = model()
    traffic.add_jam(1, 2, 0, factor=3.0, duration_s=60.0)
    assert traffic.edge_time(edge_1_to_2()) == 90.0


@pytest.mark.parametrize(
    ("factor", "duration_s"),
    [(0.9, 60.0), (math.nan, 60.0), (math.inf, 60.0), (3.0, 0.0), (3.0, -1.0), (3.0, math.nan)],
)
def test_bad_jam_is_rejected(factor: float, duration_s: float) -> None:
    with pytest.raises(ValueError, match="jam"):
        model().add_jam(1, 2, 0, factor=factor, duration_s=duration_s)


@pytest.mark.parametrize("duration_s", [0.0, -1.0, math.inf, math.nan])
def test_bad_flood_is_rejected(duration_s: float) -> None:
    with pytest.raises(ValueError, match="flood"):
        model().flood_edge(1, 2, 0, duration_s=duration_s)


def test_unknown_road_is_rejected() -> None:
    traffic = model()
    with pytest.raises(ValueError, match="no edge"):
        traffic.add_jam(4, 1, 0, factor=3.0, duration_s=60.0)
    with pytest.raises(ValueError, match="no edge"):
        traffic.flood_edge(4, 1, 0, duration_s=60.0)


def test_time_cannot_go_backwards() -> None:
    traffic = model()
    traffic.update(100.0)
    with pytest.raises(ValueError, match="backwards"):
        traffic.update(99.0)


# ------------------------------------------------------------ random jams


def city_model(seed: int, jams_per_hour: float = 30.0) -> TrafficModel:
    config = TrafficConfig(jams_per_hour=jams_per_hour, peak_hours=())
    return TrafficModel(random_city().to_road_graph(), np.random.default_rng(seed), config)


def jammed(traffic: TrafficModel) -> dict[tuple[int, int, int], float]:
    """Return every road whose factor is above free flow, with its factor."""
    found = {}
    for u, v, key in traffic.graph.edge_ids():
        edge = next(e for e in traffic.graph.neighbours(u) if (e.v, e.key) == (v, key))
        factor = traffic.congestion_factor(edge)
        if factor > 1.0:
            found[(u, v, key)] = factor
    return found


def test_random_jams_have_the_configured_strength_and_length() -> None:
    traffic = city_model(seed=4)
    traffic.update(1800.0)  # about 15 jams start together at 30 minutes
    seen = jammed(traffic)
    assert len(seen) >= 5
    assert all(3.0 <= factor <= 5.0 for factor in seen.values())
    traffic.update(1800.0 + 599.0)  # every jam lasts at least 10 minutes
    assert set(seen) <= set(jammed(traffic))
    traffic.update(1800.0 + 900.0)  # lengths are spread between 10 and 20 minutes
    still_jammed = set(seen) & set(jammed(traffic))
    assert 0 < len(still_jammed) < len(seen)
    traffic.update(1800.0 + 1200.0)  # and none lasts longer than 20 minutes
    assert not set(seen) & set(jammed(traffic))


def test_random_jam_count_matches_the_rate() -> None:
    """30 jams per hour, checked every minute for 10 hours: about 300 jams."""
    traffic = city_model(seed=5)
    started = 0
    before: set[tuple[int, int, int]] = set()
    for minute in range(1, 601):
        traffic.update(minute * 60.0)
        now = set(jammed(traffic))
        started += len(now - before)
        before = now
    # A Poisson count of mean 300 has a standard deviation of about 17.
    assert 300 - 4 * 17 <= started <= 300 + 4 * 17


def test_same_seed_gives_the_same_jams() -> None:
    first, second, other = city_model(seed=9), city_model(seed=9), city_model(seed=10)
    for traffic in (first, second, other):
        traffic.update(1800.0)
    assert jammed(first) == jammed(second)
    assert jammed(first) != jammed(other)


def test_no_random_jams_when_the_rate_is_zero() -> None:
    traffic = city_model(seed=4, jams_per_hour=0.0)
    traffic.update(DAY)
    assert jammed(traffic) == {}


# ------------------------------------------------------------ configuration


@pytest.mark.parametrize(
    "changes",
    [
        {"peak_factor": 0.9},
        {"peak_factor": math.nan},
        {"peak_hours": ((10.0, 8.0),)},
        {"peak_hours": ((-1.0, 8.0),)},
        {"peak_hours": ((20.0, 25.0),)},
        {"jams_per_hour": -1.0},
        {"jams_per_hour": math.inf},
        {"jam_factor_range": (0.5, 3.0)},
        {"jam_factor_range": (5.0, 3.0)},
        {"jam_duration_range_s": (0.0, 60.0)},
        {"jam_duration_range_s": (600.0, 60.0)},
    ],
)
def test_bad_config_is_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        TrafficConfig(**changes)


# ------------------------------------------------------------ with a real vehicle


def test_vehicle_slows_down_in_a_jam() -> None:
    graph: RoadGraph = diamond().to_road_graph()
    traffic = TrafficModel(graph, np.random.default_rng(1), NO_RANDOM_JAMS)
    traffic.add_jam(1, 2, 0, factor=2.0, duration_s=HOUR)

    class Route:
        edges = diamond().edges[:1]

    unit = Ambulance(unit_id=1, current_node=1, home_station_id=1)
    unit.assign(
        Incident(
            id=1,
            type=IncidentType.MEDICAL,
            severity=3,
            node_id=2,
            lat=12.9,
            lon=77.48,
            reported_at=0.0,
        ),
        Route(),
    )
    assert unit.advance(44.0, traffic) is False  # 30 s * 2 * 0.75 = 45 s
    assert unit.advance(1.0, traffic) is True


def test_now_is_the_time_of_the_last_update() -> None:
    traffic = model()
    assert traffic.now_s == 0.0
    traffic.update(90.0)
    assert traffic.now_s == 90.0


def test_random_jams_on_a_map_without_roads_do_nothing() -> None:
    graph = RoadGraph()
    graph.add_node(1, 12.9, 77.48)
    traffic = TrafficModel(graph, np.random.default_rng(1), TrafficConfig(jams_per_hour=1000.0))
    traffic.update(DAY)
    assert traffic.now_s == DAY


def test_traffic_rng_is_seeded_and_separate_from_the_generator_streams() -> None:
    import numpy as np

    from sim.traffic import traffic_rng

    draws = traffic_rng(5).random(4)
    assert np.allclose(draws, traffic_rng(5).random(4))
    for stream in np.random.SeedSequence(5).spawn(2):  # what IncidentGenerator uses
        assert not np.allclose(draws, np.random.default_rng(stream).random(4))
