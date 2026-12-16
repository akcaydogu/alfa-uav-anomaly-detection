import os
from pathlib import Path

import re
import pandas as pd

import psycopg

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))

DB_DSN = (
    f"host={os.environ['DB_HOST']} "
    f"port={os.environ.get('DB_PORT', '5432')} "
    f"dbname={os.environ['POSTGRES_DB']} "
    f"user={os.environ['POSTGRES_USER']} "
    f"password={os.environ['POSTGRES_PASSWORD']}"
)

FOLDER_PATTERN = re.compile(
    r"^carbonZ_\d{4}(?:-\d{2}){5}"  # carbonZ_2018-07-18-15-53-31
    r"(?:_\d+)?"                    # optional sequence
    r"_(?P<desc>.+)$"               # the rest
)

FAILURE_ALIASES = {
    "left_aileron+right_aileron": "both_ailerons",
}

TOPICS = {
    "mavros-nav_info-roll":     {"field.commanded": "roll_cmd",     "field.measured": "roll_meas"},
    "mavros-nav_info-pitch":    {"field.commanded": "pitch_cmd",    "field.measured": "pitch_meas"},
    "mavros-nav_info-yaw":      {"field.commanded": "yaw_cmd",      "field.measured": "yaw_meas"},
    "mavros-nav_info-airspeed": {"field.commanded": "airspeed_cmd", "field.measured": "airspeed_meas"},
    "mavros-nav_info-errors":   {"field.alt_error": "alt_error",
                                 "field.aspd_error": "aspd_error",
                                 "field.xtrack_error": "xtrack_error"},
    "mavros-nav_info-velocity": {"field.meas_x": "vel_x", "field.meas_y": "vel_y", "field.meas_z": "vel_z"},
    "mavros-vfr_hud":           {"field.throttle": "throttle",
                                 "field.groundspeed": "groundspeed",
                                 "field.climb": "climb"},
    "mavros-global_position-rel_alt": {"field.data": "rel_alt"},
}

BASE_TOPIC = "mavros-nav_info-roll"          # the "clock" every other topic is aligned to
MERGE_TOLERANCE_NS = 1_000_000_000           # ignore values older than 1 second

SKIP_SUFFIX = "no_ground_truth"

TELEMETRY_COLUMNS = [
    "ts", "t_rel",
    "roll_cmd", "roll_meas", "pitch_cmd", "pitch_meas",
    "yaw_cmd", "yaw_meas", "airspeed_cmd", "airspeed_meas",
    "alt_error", "aspd_error", "xtrack_error",
    "vel_x", "vel_y", "vel_z",
    "throttle", "groundspeed", "climb", "rel_alt",
    "is_failure",
]

def insert_flight(conn, info, telemetry):
    """Inserts one row into flights and returns the new flight_id."""
    failure_start = None
    if info["failure_start_ns"] is not None:
        failure_start = pd.to_datetime(info["failure_start_ns"], unit="ns", utc=True)

    row = conn.execute(
        """
        INSERT INTO flights (sequence_name, failure_type, failed_surface, emr_traj,
                             start_time, end_time, failure_start_time,
                             duration_s, sample_count)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING flight_id
        """,
        (
            info["sequence_name"],
            info["failure_type"],
            info["failed_surface"],
            info["emr_traj"],
            telemetry["ts"].iloc[0],
            telemetry["ts"].iloc[-1],
            failure_start,
            float(telemetry["t_rel"].iloc[-1]),
            len(telemetry),
        ),
    ).fetchone()
    return row[0]


def copy_telemetry(conn, flight_id, telemetry):
    """Bulk-loads one flight's telemetry with COPY."""
    data = telemetry[TELEMETRY_COLUMNS]
    data = data.astype(object).where(data.notna(), None)   # NaN -> None (SQL NULL)

    columns = ", ".join(["flight_id", *TELEMETRY_COLUMNS])
    with conn.cursor() as cur:
        with cur.copy(f"COPY telemetry ({columns}) FROM STDIN") as copy:
            for row in data.itertuples(index=False, name=None):
                copy.write_row((flight_id, *row))

def read_topic(folder, topic, columns):
    """Reads one topic CSV, keeps only the needed columns and renames them."""
    path = folder / f"{folder.name}-{topic}.csv"
    if not path.exists():
        return None

    df = pd.read_csv(path, usecols=["%time", *columns.keys()])
    df = df.rename(columns={"%time": "time_ns", **columns})
    return df.sort_values("time_ns")


def build_telemetry(folder, failure_start_ns):
    """Aligns all topics to the base topic's timestamps."""
    data = read_topic(folder, BASE_TOPIC, TOPICS[BASE_TOPIC])
    if data is None:
        raise FileNotFoundError(f"Base topic missing in {folder.name}")

    for topic, columns in TOPICS.items():
        if topic == BASE_TOPIC:
            continue

        df = read_topic(folder, topic, columns)
        if df is None:
            print(f"  missing topic {topic}, filling with NULL")
            for col in columns.values():
                data[col] = float("nan")
            continue

        data = pd.merge_asof(
            data, df,
            on="time_ns",
            direction="backward",
            tolerance=MERGE_TOLERANCE_NS,
        )

    data["ts"] = pd.to_datetime(data["time_ns"], unit="ns", utc=True)
    data["t_rel"] = (data["time_ns"] - data["time_ns"].iloc[0]) / 1e9

    if failure_start_ns is None:
        data["is_failure"] = False
    else:
        data["is_failure"] = data["time_ns"] >= failure_start_ns

    return data

def parse_failure_type(desc):
    """'engine_failure_with_emr_traj' -> ('engine', True)"""
    emr_traj = desc.endswith("_with_emr_traj")
    if emr_traj:
        desc = desc.removesuffix("_with_emr_traj")

    if desc == "no_failure":
        return "none", emr_traj

    failure_type = desc.removesuffix("_failure").rstrip("_").replace("__", "+")
    failure_type = FAILURE_ALIASES.get(failure_type, failure_type)
    return failure_type, emr_traj

def find_failure_start(folder):
    status_files = sorted(folder.glob("*-failure_status-*.csv"))
    if not status_files:
        return "none", None
    
    surfaces = []
    start_times = []
    for f in status_files:
        surface = f.stem.split("failure_status-")[1]
        surfaces.append(surface)

        df = pd.read_csv(f)
        active = df[df["field.data"] != 0]
        if not active.empty:
            start_times.append(int(active["%time"].min()))
    
    failure_start_ns = min(start_times) if start_times else None
    return "+".join(surfaces), failure_start_ns

def parse_flight_folder(folder):
    match = FOLDER_PATTERN.match(folder.name)
    if not match:
        raise ValueError(f"Unexpected folder name: {folder.name}")

    
    failure_type, emr_traj = parse_failure_type(match.group("desc"))
    failed_surface, failure_start_ns = find_failure_start(folder)

    return {
        "sequence_name": folder.name,
        "failure_type": failure_type,
        "failed_surface": failed_surface,
        "emr_traj": emr_traj,
        "failure_start_ns": failure_start_ns,
    }

def main():
    folders = sorted(p for p in DATA_DIR.iterdir() if p.is_dir())
    print(f"Found {len(folders)} flight folders in {DATA_DIR}")

    with psycopg.connect(DB_DSN, autocommit=True) as conn:
        conn.execute("TRUNCATE flights RESTART IDENTITY CASCADE")
        print("Tables cleared\n")

        loaded = 0
        for folder in folders:
            if folder.name.endswith(SKIP_SUFFIX):
                print(f"SKIP {folder.name}")
                continue

            info = parse_flight_folder(folder)
            telemetry = build_telemetry(folder, info["failure_start_ns"])

            with conn.transaction():
                flight_id = insert_flight(conn, info, telemetry)
                copy_telemetry(conn, flight_id, telemetry)

            loaded += 1
            print(f"[{loaded:2d}] flight_id={flight_id:<3} "
                  f"{info['failure_type']:<24} rows={len(telemetry)}")

        conn.execute("ANALYZE flights")
        conn.execute("ANALYZE telemetry")

        n_flights = conn.execute("SELECT COUNT(*) FROM flights").fetchone()[0]
        n_rows = conn.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0]
        print(f"\nLoaded {n_flights} flights, {n_rows} telemetry rows")

if __name__ == "__main__":
    main()
 
