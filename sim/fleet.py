"""Where the stations are and which units they own.

Stations are placed at fixed fractions of the map area and snapped to the
nearest road junction, so the layout works for any map area. Their names are
generic on purpose: they are simulated, not real buildings.

Used by the database seed (db/seed.py) and by the headless run, so both get
exactly the same fleet.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from core.incident import StationKind
from core.vehicles import Ambulance, FireEngine, PoliceCar, UnitType, Vehicle
from sim.road_graph import RoadGraph


@dataclass(frozen=True)
class StationSpec:
    """One station of the layout.

    ``position`` is (fraction south->north, fraction west->east) of the map.
    """

    name: str
    kind: StationKind
    position: tuple[float, float]
    unit_type: UnitType
    count: int
    call_sign_prefix: str


STATION_LAYOUT: tuple[StationSpec, ...] = (
    StationSpec(
        "Simulated Hospital A", StationKind.HOSPITAL, (0.3, 0.3), UnitType.AMBULANCE, 3, "AMB-A"
    ),
    StationSpec(
        "Simulated Hospital B", StationKind.HOSPITAL, (0.7, 0.7), UnitType.AMBULANCE, 3, "AMB-B"
    ),
    StationSpec(
        "Simulated Fire Station", StationKind.FIRE, (0.5, 0.5), UnitType.FIRE_ENGINE, 2, "FIRE"
    ),
    StationSpec(
        "Simulated Police North", StationKind.POLICE, (0.8, 0.2), UnitType.POLICE_CAR, 2, "POL-N"
    ),
    StationSpec(
        "Simulated Police South", StationKind.POLICE, (0.2, 0.8), UnitType.POLICE_CAR, 2, "POL-S"
    ),
)

_UNIT_CLASSES: dict[UnitType, type[Vehicle]] = {
    UnitType.AMBULANCE: Ambulance,
    UnitType.FIRE_ENGINE: FireEngine,
    UnitType.POLICE_CAR: PoliceCar,
}


@dataclass(frozen=True)
class PlacedStation:
    """A station of the layout together with the junction it stands on."""

    spec: StationSpec
    node_id: int


def place_stations(graph: RoadGraph) -> list[PlacedStation]:
    """Return every station of ``STATION_LAYOUT`` snapped to a junction of ``graph``."""
    positions = [graph.position(node) for node in graph.node_ids()]
    if not positions:
        raise ValueError("the map has no junctions")
    south, north = min(p[0] for p in positions), max(p[0] for p in positions)
    west, east = min(p[1] for p in positions), max(p[1] for p in positions)
    placed = []
    for spec in STATION_LAYOUT:
        up, right = spec.position
        node = graph.nearest_node(south + up * (north - south), west + right * (east - west))
        placed.append(PlacedStation(spec, node))
    return placed


def build_fleet(stations: list[PlacedStation]) -> tuple[list[Vehicle], dict[int, int]]:
    """Create idle units at their stations, for a run without a database.

    Stations are numbered 1, 2, ... in layout order and units 1, 2, ... in
    the same order. Returns the units and a map station id -> junction.
    """
    units: list[Vehicle] = []
    station_nodes: dict[int, int] = {}
    for station_id, station in enumerate(stations, start=1):
        station_nodes[station_id] = station.node_id
        unit_class = _UNIT_CLASSES[station.spec.unit_type]
        for _ in range(station.spec.count):
            units.append(unit_class(len(units) + 1, station.node_id, station_id))
    return units, station_nodes


def fleet_from_records(
    records: Iterable[tuple[int, UnitType, int]], station_nodes: Mapping[int, int]
) -> list[Vehicle]:
    """Create idle units from stored rows (unit id, unit type, station id).

    Each unit starts at its station's junction. Used when the units come from
    the database, so the simulation uses the database ids.
    """
    units: list[Vehicle] = []
    for unit_id, unit_type, station_id in records:
        if station_id not in station_nodes:
            raise ValueError(f"unit {unit_id} belongs to unknown station {station_id}")
        units.append(_UNIT_CLASSES[unit_type](unit_id, station_nodes[station_id], station_id))
    return units
