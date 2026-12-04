# Security checklist

Each requirement from the project brief, how it is enforced, and its status.
Status: ⬜ planned · 🟡 partial · ✅ done (with test / tool that proves it).

| # | Requirement | How it is enforced | Milestone | Status |
|---|---|---|---|---|
| 1 | No secrets in code or Git | `.env` git-ignored; `.env.example` has placeholders only; `detect-secrets` pre-commit hook + `.secrets.baseline` | M0 | ✅ |
| 2 | Required secrets validated at start-up | `server/config.py` (pydantic-settings) refuses a missing, `CHANGE_ME` or short (< 32 bytes) `JWT_SECRET` and a missing or placeholder `DATABASE_URL`; both held as `SecretStr` (`test_weak_or_missing_jwt_secret_is_refused`, `test_missing_or_placeholder_database_url_is_refused`, `test_secrets_are_hidden_when_printed`) | M7 | ✅ |
| 3 | Argon2id password hashing, no user enumeration | `server/auth.py`: Argon2id (RFC 9106 settings), salted, damaged hash = wrong password; strength rules; unknown users are checked against a dummy hash so every failure costs the same and returns the same 401 message (`test_login_gives_the_same_answer_for_every_failure`, `test_unknown_user_still_costs_one_password_check`) | M5/M7 | ✅ |
| 4 | JWT HS256, ≤ 30 min expiry, claims validated, `none` rejected | `server/auth.py`: `algorithms=["HS256"]` fixed; `sub`, `role`, `iat`, `exp` required; lifetime 1–30 min enforced in settings and token code (`test_unsigned_none_algorithm_token_is_refused`, `test_other_algorithm_is_refused_even_with_the_right_secret`, `test_expired_token_is_refused`, `test_tampered_token_is_refused`, `test_token_without_a_required_claim_is_refused`, `test_login_token_lifetime`) | M7 | ✅ |
| 5 | Role-based access on every non-public route | `server/routes/__init__.py` `require(permission)` dependency: 401 without a valid token, 403 for the wrong role; only `/health` and `/auth/login` are public; the WebSocket needs a valid token as its first message within 5 s (never in the URL), else it is closed with code 1008 (`test_every_protected_route_needs_a_token`, `test_admin_routes_refuse_dispatchers`, `test_dispatcher_routes_admit_dispatchers_and_admins`, `test_live_feed_refuses_a_bad_first_message`) | M7 | ✅ |
| 6 | Strict input validation | `server/schemas.py`: Pydantic v2, `extra="forbid"`, strict types, bounds, enums; reports outside the map area refused; path IDs bounded and pattern-checked; 422 answers never echo the input (`test_bad_incident_reports_are_refused`, `test_dispatch_needs_a_positive_integer_id`, `test_road_ids_must_look_like_u_v_key`, `test_validation_errors_never_echo_the_input`) | M7 | ✅ |
| 7 | No SQL injection | all queries in `db/repository.py` via ORM / expression language (bound parameters; test with `' OR '1'='1`); `scripts/check_sql_formatting.py` in pre-commit + CI; bandit B608 | M0/M5 | ✅ |
| 8 | Rate limiting | slowapi per client IP: `LOGIN_RATE_LIMIT` (5/minute) on login, `WRITE_RATE_LIMIT` (60/minute) on every write; 429 when exceeded (`test_login_is_rate_limited`, `test_writes_are_rate_limited`) | M7 | ✅ |
| 9 | Request size limits | `RequestContextMiddleware`: bodies over 16 KB get 413 and bodies without `Content-Length` get 411, both before reading; list pages at most 200; WebSocket messages at most 16 KB (uvicorn) and 4 KB for the auth message; per-viewer queue of 10 snapshots, drop oldest, disconnect after 50 dropped (`test_large_body_is_refused_before_it_is_read`, `test_body_without_a_declared_size_is_refused`, `test_incident_list_bounds`, `test_live_feed_cuts_off_a_client_that_falls_behind`) | M7 | ✅ |
| 10 | CORS allowlist | `CORS_ORIGINS` from env, `*` refused at start-up, `allow_credentials=False` (tokens travel in a header, not cookies) (`test_cors_wildcard_is_refused`, `test_cors_allows_only_listed_origins`) | M7 | ✅ |
| 11 | No internals in error responses | `server/errors.py` maps expected errors to 400/403/404/409/422 with a short message; any other error is logged in full and answered `{"detail": "internal server error", "request_id": ...}` (`test_unexpected_errors_show_only_a_request_id`) | M7 | ✅ |
| 12 | Debug off, Swagger only when `ENV=dev` | `create_app`: `debug=False`; `/docs` and `/openapi.json` exist only when `ENV=dev`; default `ENV` is `prod`; no `Server` header (`test_swagger_only_in_dev`, `test_safe_defaults`) | M7 | ✅ |
| 13 | Concurrency safety | two locks with a documented ordering rule; no I/O or route search under the units lock (engine too, tested); 60-thread race test (`tests/integration/test_race.py`); clock thread reports a crashed tick in `clock.error` and stops (`tests/unit/test_clock.py`) | M4/M6 | ✅ |
| 14 | Pinned dependencies, no known CVEs | exact `==` pins; `pip-audit` in CI | M0 | ✅ |
| 15 | Static analysis clean | `bandit -ll` in CI | M0 | ✅ |
| 16 | Safe file paths | map cache has a fixed name inside `data/` (`sim/loader.py`, tested); `LOG_FILE` must be a plain file name and always lands inside `logs/` (`test_log_file_must_be_a_plain_name_inside_logs`, `test_log_path_is_inside_the_logs_folder`) | M2/M7 | ✅ |
| 17 | Least exposure | binds `127.0.0.1` unless `HOST` is set, with a warning in the log when it is; `/health` returns only its status; request logs hold method, path, status, time, IP and request ID only, never bodies or tokens (`test_safe_defaults`, `test_health_is_public_and_says_only_ok`, `test_every_request_is_logged_without_secrets`); README LAN guide: trusted network only, firewall rule for the private profile only, PostgreSQL stays on `127.0.0.1`, HTTPS for anything beyond the lab; `load_test.py` warns before sending a password over plain HTTP to another machine (`test_plain_http_to_another_machine_gets_a_warning`) | M7/M8 | ✅ |

## Database

- The app connects as `dispatch_app`, which owns only its two databases and is not a superuser.
- Database URLs and `ADMIN_PASSWORD` come only from the environment / `.env`, held as
  `SecretStr` so they are not printed by accident.
- `db/seed.py` refuses a missing or weak admin password before writing anything.
- The integration tests refuse to wipe any database whose name does not end in `_test`.

## Accepted pip-audit findings

None.
