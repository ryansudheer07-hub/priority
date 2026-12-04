# Architecture

> Living document. Each milestone adds its section.

## Layers

```
 dispatcher machines ──HTTP/WS──►  server/  (FastAPI, auth, REST, WebSocket)
                                      │
                                      ▼
                    core/ DispatchManager  ◄── sim/ SimulationClock thread
                    (queue + unit registry,     (traffic, generator,
                     two locks)                  routing, engine)
                                      │
                                      ▼
                         db/ repository.py ──► PostgreSQL
```

- `core/` — pure domain objects; no networking, no SQL, no import of `sim/`.
- `sim/` — road graph, our own Dijkstra/A*, traffic model, seeded incident generator, clock.
- `db/` — the only place that talks to the database (`repository.py`).
- `server/` — the only place that talks HTTP/WebSocket.

## Domain model (M1)

| Abstract class | Concrete classes | What differs (polymorphism) |
|---|---|---|
| `Vehicle` | `Ambulance`, `FireEngine`, `PoliceCar` | `can_handle()`, `speed_factor()` |
| `User` | `Dispatcher`, `Admin` | `role`, `permissions()` |

Every custom exception inherits from `DispatchError`.

| Unit | Incident types it handles |
|---|---|
| Ambulance | MEDICAL, TRAFFIC_ACCIDENT |
| Fire engine | FIRE |
| Police car | CRIME |

### Vehicle state machine

```
          assign()            arrive()            complete()
  IDLE ─────────────► EN_ROUTE ─────────► ON_SCENE ─────────► RETURNING
   ▲  ◄── release() ──────┘                                       │
   │      (no route found after reserving)                        │
   └────────────────────────── arrive() ──────────────────────────┘
```

Only the arrows above are allowed (`ALLOWED_TRANSITIONS` in `core/vehicles.py`).
Anything else raises `InvalidStateTransitionError` and leaves the unit unchanged.

### Design choices

- **Priority order** of incidents: severity (5 first), then earliest report, then lowest id.
- **Ageing:** effective priority = severity + ageing rate × seconds waited.
- **Emergency speed:** 0.75 × normal travel time on the way to an incident; normal
  travel time on the way home (no sirens).
- **Protocols** in `core/vehicles.py` describe what a vehicle needs from a road, route
  and graph, so `core/` does not depend on `sim/`.
- **Closed road:** its travel time is infinite, so a unit waits in front of it.

## Road graph and routing (M2)

- **Adjacency list** (`RoadGraph`): a dictionary from node to the list of roads leaving
  it. Memory O(V + E); listing a node's roads is immediate.
- **Dijkstra and A\*** share one search loop with a `heapq` min-heap. The only difference
  is the estimate of the time left: 0 for Dijkstra, straight-line distance ÷ top speed
  for A\*. The docstring of `astar()` explains why that estimate is admissible.
- **Closed roads** are a frozenset that is replaced, never modified (snapshot swap).
  Readers need no lock; writers use a lock so that no change is lost.
- **Congestion below 1 is rejected**, because it would make the A\* estimate too high.
- **Map loading:** only the largest strongly connected part of the map is kept, so every
  node can reach every other node. The map is saved with an atomic file replace, and the
  area is stored with it, so changing the area downloads a new map.

## Traffic and incidents (M3)

- **Congestion factor** per road, always >= 1: rush hour (default x1.8 from 08:00-10:00
  and 17:00-20:00), random jams (x3-x5 for 10-20 minutes), floods (impassable for a set
  time, then reopen by themselves). A jam and rush hour do not multiply: the slower wins.
- **Closures** are stored only in `RoadGraph`; `TrafficModel.close_edge` passes them on.
  A closure lasts until someone reopens the road.
- **Thread safety:** all traffic data is one frozen snapshot, swapped in under a writer
  lock. Route searches read it without a lock (thousands of reads per search, one write
  per tick).
- **Incident arrivals** are a seeded Poisson process. The rate is higher in rush hour, so
  we use *thinning*: draw exponential gaps at the highest rate and keep each candidate
  with probability rate(t) / highest rate.
- **Repeatability:** one seed is split into two independent streams (arrivals, service
  times). The same seed gives the same incidents whatever the tick length.
- **Service time** on scene is log-normal with a configurable mean per incident type.
- Simulation time 0 is midnight of day 1.

## Dispatch, scheduling and concurrency (M4)

### Strategies and policies

| Interface | Implementations | Used for |
|---|---|---|
| `DispatchStrategy` | `NaiveStrategy` (straight line), `SmartStrategy` (A* time) | which unit goes |
| `SchedulingPolicy` | `FCFSPolicy` (deque), `PriorityPolicy` (heap), `PriorityAgeingPolicy` (heap) | which incident goes next |

- **Ageing on a heap:** priority = severity + rate × waiting time. Every incident ages
  at the same rate, so the order depends only on `severity - rate × reported_at`, a
  value fixed at report time. A normal heap therefore works (O(log n)).
- **Requeue:** an incident that could not be dispatched goes back to the *front* under
  FCFS, and to its normal place under the priority policies.
- `SmartStrategy` takes an optional `eta_predictor` for the later ML model.

### DispatchManager (producer–consumer)

```
 request threads ── report() ──►  [ queue: SchedulingPolicy ]  ── dispatch_next() ──► clock thread
   (producers)                         _queue_lock                    (consumer)
                                                                         │
                                       [ units: dict id → Vehicle ] ◄────┘
                                              _units_lock
```

| Shared state | Protected by |
|---|---|
| waiting queue, set of reported ids | `_queue_lock` |
| unit registry, every `Vehicle`, current strategy | `_units_lock` |

- **Lock ordering rule:** if both locks are ever needed, take `_queue_lock` first, then
  `_units_lock`. Today no method holds both at once.
- **Critical section:** "find idle units → choose one → mark it assigned" runs under
  `_units_lock` as one step, so two threads can never take the same unit.
- **No slow work under a lock:** saving to the database and the final route search run
  with no lock held. The unit is reserved first, so nobody else can take it meanwhile;
  if no route is found, the unit is released and the incident goes back in the queue.
  (`SmartStrategy` does search routes inside the critical section, because the choice
  depends on them. That is the cost of a better choice: about 58 ms per dispatch on the
  real map with 9 units.)
- **Save before queue:** `report()` saves the incident before queueing it, so nothing is
  dispatched without a stored record.
- **Race demo:** `use_locks=False` (demo only) plus a test hook that sleeps inside the
  critical section. Without locks, all 60 threads pick the same unit and 59 incidents
  are lost; with locks, 0. Without the sleep the race was not seen in 50 runs, because
  Python's GIL rarely switches threads at that exact point. Rare is not never.

## Data model (M5)

```
 app_user ─┬──< sim_run ──< incident >── incident_type
           └────────────────< incident (reported_by, optional)
 station ──< unit >── unit_type
 unit ──< dispatch >── incident         (one dispatch per incident)
 request_log                            (stands alone)
```
`A ──< B` means one A has many B (B holds the foreign key). All foreign keys use
`ON DELETE RESTRICT`.

- **3NF:** names of types live once in `unit_type` / `incident_type`; a dispatch does not
  repeat the run id (it follows from its incident).
- **Database rules:** CHECK constraints for every range and allowed value, unique
  usernames / call signs / station names, one dispatch per incident.
- **PostgreSQL objects** (`db/sql/postgres_objects.sql`, applied by migration 0001):
  - view `v_open_incidents` (joins incident, type, dispatch, unit)
  - trigger `trg_mark_unit_busy`: inserting a dispatch marks the unit `EN_ROUTE` and the
    incident `DISPATCHED` in the same transaction
  - indexes `idx_incident_run (run_id, reported_at)` and `idx_dispatch_unit (unit_id, assigned_at)`
  - partial unique index `uq_dispatch_one_open_per_unit`: a unit can have only one
    dispatch that is not completed, so the database also refuses double assignment
- **Incident ids** come from the identity sequence (`Repository.next_incident_id`), so the
  domain object has its id before it is saved.
- **Sessions:** one short session per repository call; sessions are never shared
  between threads.
- **Times:** `*_at` columns of type double are simulation seconds; timestamp-with-time-zone
  columns are real time.


## Simulation clock and engine (M6)

`sim/clock.py` runs a background thread that calls `SimulationEngine.tick(tick_s)` and then
repeats every `real_tick_s` real seconds (defaults: 15 simulated seconds per tick, one tick
per real second). It uses `threading.Event` objects for pause / resume / stop and to wake
early when the interval changes. If a tick raises, the
clock logs the error, keeps it in `clock.error` and stops, so a crash is visible.

Each tick covers the interval ending at the new `now` (`sim/engine.py`):

1. Move the clock to `now`; update traffic (rush hour, jams, floods).
2. Report every incident generated before `now` to the DispatchManager (producer).
3. Dispatch waiting incidents (consumer) until the queue is empty or the first one cannot be
   served yet (no suitable idle unit, or no route). It stays first in the queue and is retried
   next tick. This is head-of-line blocking, accepted for simplicity.
4. Move every unit not dispatched in this tick. Arrivals start the service time (log-normal);
   finished units resolve the incident and drive home; units back home become idle.
5. **Re-route:** if the rest of a unit's route is now more than 20% slower than when it was
   planned (a jam, a flood, a closed road), search again from the next junction ahead and
   switch if that is faster. Progress on a half-driven road is kept
   (`Vehicle.change_route_ahead`). After every check the plan is renewed, so a slowdown that
   hits every road (rush hour) costs one search, not one per tick.
6. Publish a new immutable `EngineSnapshot` with one assignment (for the WebSocket in M7).
   A manual dispatch also publishes a fresh snapshot, so `GET /units` shows the busy unit at once.

**Locks:** units are changed only inside `DispatchManager.units_locked()`. Route searches and
recorder calls (database I/O) happen with no lock held. Arrival times have tick resolution.

**Headless run:** `python scripts/run_headless.py --strategy smart --policy priority_ageing --seed 42`
simulates 24 hours from midnight on the cached map with the station layout of `sim/fleet.py`
(the same layout the database seed uses) and prints mean / median / p90 response time. The
same seed always prints the same numbers. By default the run is stored in the database
(units from the `unit` table, `RunStore` for incidents, `RunRecorder` for dispatches and unit
states, `finished_at` set at the end); `--no-db` skips it. Storing does not change the result. On the real map (seed 42): 110 incidents, smart
mean 221 s (p90 375 s), naive 227 s (p90 386 s); FCFS p90 386 s vs priority 375 s.

## Server (M7)

`server/main.py` `create_app(settings)` builds the FastAPI app; `python -m server.main` serves
it with uvicorn. The pieces:

| Module | Role |
|---|---|
| `server/config.py` | `Settings` from env / `.env`; refuses weak or placeholder secrets, `*` CORS, unsafe log paths |
| `server/auth.py` | Argon2id login (dummy hash for unknown users), HS256 tokens with `sub`, `role`, `iat`, `exp` |
| `server/routes/` | one module per area (`auth`, `incidents`, `units`, `kpis`, `sim`); `require(permission)` gives 401/403 |
| `server/schemas.py` | Pydantic request and response models (`extra="forbid"`, strict types, bounds) |
| `server/errors.py` | expected errors → 400/403/404/409/422; validation errors never echo the input |
| `server/runtime.py` | `SimulationRuntime`: owns at most one live run (engine + clock + `RunRecorder`) |
| `server/ws.py` | `LiveBroadcaster` and `WS /ws/live` |
| `server/logging_conf.py` | rotating `logs/server.log` plus console; time, level, thread, request ID |

**A request:** `RequestContextMiddleware` (plain ASGI) gives it a request ID (a `ContextVar`,
returned as `X-Request-ID`), refuses bodies over 16 KB (413) or without `Content-Length`
(411) before reading them, times it and writes one `request_log` row on a worker thread.
Unexpected errors are caught here too, so the 500 answer and the logged traceback carry the
same request ID. CORS allows only the listed origins. slowapi limits login and writes per IP.

**Threads:** endpoints are plain `def`, so each runs on an AnyIO worker thread; many
dispatchers can report and dispatch at once. The clock runs on its own thread. The engine
lock serialises a tick against a manual dispatch; inside it the manager's queue and units
locks keep their order (engine → queue → units). `SimulationRuntime._lock` serialises
start / pause / resume / stop / rule changes; the clock thread never takes it.

**Live feed:** after each tick the clock thread calls `LiveBroadcaster.publish_snapshot`,
which encodes the snapshot once and puts it on every viewer's queue with
`loop.call_soon_threadsafe` (it never waits for a viewer). Each viewer has a bounded
`deque` (`WS_QUEUE_SIZE`): when full the oldest snapshot is dropped. A viewer that has lost
more than `WS_MAX_DROPPED` snapshots is closed with code 1013. The first client message must
be `{"token": "..."}` within 5 s; anything else closes with 1008. Tokens never travel in the
URL, so they do not end up in access logs.

## Demo scripts (M8)

- `scripts/race_test.py` builds a `DispatchManager` with `use_locks=True` and `False`, puts a
  short sleep in `critical_section_hook` (between choosing an idle unit and assigning it) and
  releases many threads through a `threading.Barrier`. It counts assigned, queued,
  double-booked and lost incidents; the exit code fails if the locked run is ever unsafe.
- `scripts/load_test.py` runs N client threads, each with its own keep-alive `http.client`
  connection and a seeded random mix of requests. A `Stats` object (one lock) counts answers
  per sampling window and in total; a sampler thread writes one CSV row per window with
  psutil readings of this machine and, optionally, the server process. The CSV always goes to
  `logs/`, named by the start time, never by user input.
