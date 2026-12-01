-- =========================================================
-- ALFA UAV Anomaly Detection - Database Schema
-- Runs automatically ONLY on the first of the
-- PostgreSQL container
-- =========================================================

-- 1) FLIGHTS:
CREATE TABLE IF NOT EXISTS flights (
    flight_id          SERIAL     PRIMARY KEY,
    sequence_name      TEXT       NOT NULL UNIQUE,
    failure_type       TEXT       NOT NULL,
    failed_surface     TEXT       NOT NULL,
    emr_traj           BOOLEAN    NOT NULL DEFAULT FALSE,
    start_time         TIMESTAMPTZ NOT NULL,
    end_time           TIMESTAMPTZ NOT NULL,
    failure_start_time TIMESTAMPTZ,
    duration_s         REAL       NOT NULL,
    sample_count       INTEGER    NOT NULL
);

-- 2) TELEMETRY
CREATE TABLE IF NOT EXISTS telemetry (
    id           BIGSERIAL  PRIMARY KEY,
    flight_id    INTEGER    NOT NULL REFERENCES flights(flight_id) ON DELETE CASCADE,
    ts           TIMESTAMPTZ NOT NULL,
    t_rel        REAL       NOT NULL,

    -- autopilot target vs measured values
    roll_cmd     REAL,      roll_meas REAL,
    pitch_cmd    REAL,      pitch_meas REAL,
    yaw_cmd      REAL,      yaw_meas REAL,
    airspeed_cmd REAL,      airspeed_meas REAL,

    -- navigating errors
    alt_error    REAL,
    aspd_error   REAL,
    xtrack_error REAL,

    -- measured velocity
    vel_x        REAL,      vel_y REAL, vel_z REAL,

    -- HUD values and relative altitude
    thorttle     REAL,
    groundspeed  REAL,
    climb        REAL,
    rel_alt      REAL,
    
    is_failure   BOOLEAN    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_telemetry_flight_ts ON telemetry (flight_id, ts);

-- 3) MODEL RUNS: 
CREATE TABLE IF NOT EXISTS model_runs (
    run_id          SERIAL     PRIMARY KEY,
    algorithm       TEXT       NOT NULL,
    params          JSONB,
    train_flights   INTEGER[],
    test_flightst   INTEGER[],
    accuracy        REAL,
    precision_score REAL,
    recall_score    REAL,
    f1_score        REAL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 4) PREDICTIONS:
CREATE  TABLE IF NOT EXISTS predictions (
    id           BIGSERIAL PRIMARY KEY,
    run_id       INTEGER   NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    telemetry_id BIGINT    NOT NULL REFERENCES telemetry(id) ON DELETE CASCADE,
    predicted    BOOLEAN   NOT NULL,
    score        REAL
);

CREATE INDEX IF NOT EXISTS idx_predictions_run       ON predictions (run_id);
CREATE INDEX IF NOT EXISTS idx_predictions_telemetry ON predictions (telemetry_id);
