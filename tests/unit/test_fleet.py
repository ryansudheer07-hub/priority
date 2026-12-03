"""Tests for sim/fleet.py: where stations go and which units they own."""

from collections import Counter

import pytest

from core.incident import StationKind
from core.vehicles import Ambulance, FireEngine, PoliceCar, UnitType, VehicleStatus
from sim.fleet import STATION_LAYOUT, build_fleet, place_stations
from tests.fixtures.graphs import diamond, random_city


def test_layout_has_twelve_units_in_five_stations() -> None:
    assert len(STATION_LAYOUT) == 5
    counts: Counter[UnitType] = Counter()
    for spec in STATION_LAYOUT:
        counts[spec.unit_type] += spec.count
    assert counts == {UnitType.AMBULANCE: 6, UnitType.FIRE_ENGINE: 2, UnitType.POLICE_CAR: 4}


def test_stations_snap_to_the_junction_nearest_their_map_fraction() -> None:
    graph = random_city(size=12).to_road_graph()
    placed = place_stations(graph)
    assert [p.spec for p in placed] == list(STATION_LAYOUT)
    positions = [graph.position(n) for n in graph.node_ids()]
    south, north = min(p[0] for p in positions), max(p[0] for p in positions)
    west, east = min(p[1] for p in positions), max(p[1] for p in positions)
    for station in placed:
        up, right = station.spec.position
        target = (south + up * (north - south), west + right * (east - west))
        assert station.node_id == graph.nearest_node(*target)
    assert len({p.node_id for p in placed}) == 5  # all different junctions


def test_south_west_station_is_south_west_of_the_north_east_one() -> None:
    graph = random_city(size=12).to_road_graph()
    by_name = {p.spec.name: p for p in place_stations(graph)}
    a = graph.position(by_name["Simulated Hospital A"].node_id)  # (0.3, 0.3)
    b = graph.position(by_name["Simulated Hospital B"].node_id)  # (0.7, 0.7)
    assert a[0] < b[0] and a[1] < b[1]


def test_empty_map_is_refused() -> None:
    from sim.road_graph import RoadGraph

    with pytest.raises(ValueError, match="no junctions"):
        place_stations(RoadGraph())


def test_build_fleet_numbers_stations_and_units_from_one() -> None:
    graph = random_city().to_road_graph()
    placed = place_stations(graph)
    units, station_nodes = build_fleet(placed)
    assert station_nodes == {i + 1: p.node_id for i, p in enumerate(placed)}
    assert [u.unit_id for u in units] == list(range(1, 13))
    assert [type(u) for u in units] == [Ambulance] * 6 + [FireEngine] * 2 + [PoliceCar] * 4
    for unit in units:
        assert unit.current_node == station_nodes[unit.home_station_id]
        assert unit.status is VehicleStatus.IDLE
    assert Counter(u.home_station_id for u in units) == {1: 3, 2: 3, 3: 2, 4: 2, 5: 2}


def test_layout_kinds_match_their_units() -> None:
    kinds = {
        UnitType.AMBULANCE: StationKind.HOSPITAL,
        UnitType.FIRE_ENGINE: StationKind.FIRE,
        UnitType.POLICE_CAR: StationKind.POLICE,
    }
    assert all(kinds[spec.unit_type] is spec.kind for spec in STATION_LAYOUT)


def test_tiny_map_may_put_stations_on_the_same_junction() -> None:
    placed = place_stations(diamond().to_road_graph())
    assert len(placed) == 5


def test_fleet_from_records_uses_the_given_ids_and_station_junctions() -> None:
    from sim.fleet import fleet_from_records

    records = [(11, UnitType.FIRE_ENGINE, 2), (12, UnitType.AMBULANCE, 1)]
    units = fleet_from_records(records, {1: 100, 2: 200})
    assert [(type(u), u.unit_id, u.home_station_id, u.current_node) for u in units] == [
        (FireEngine, 11, 2, 200),
        (Ambulance, 12, 1, 100),
    ]


def test_fleet_from_records_refuses_an_unknown_station() -> None:
    from sim.fleet import fleet_from_records

    with pytest.raises(ValueError, match="station 9"):
        fleet_from_records([(1, UnitType.POLICE_CAR, 9)], {1: 100})
