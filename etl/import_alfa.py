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

    flights = []
    for folder in folders:
        if folder.name.endswith(SKIP_SUFFIX):
            print(f"SKIP {folder.name}")
            continue

        info = parse_flight_folder(folder)
        flights.append(info)

        telemetry = build_telemetry(folder, info["failure_start_ns"])

        duration = telemetry["t_rel"].iloc[-1]
        failure_ratio = telemetry["is_failure"].mean() * 100
        null_cells = int(telemetry.isna().sum().sum())

        print(f"{info['failure_type']:<22} rows={len(telemetry):>5} "
              f"dur={duration:6.1f}s failure={failure_ratio:5.1f}% "
              f"nulls={null_cells:>4} "
              f"{telemetry['ts'].iloc[0]:%Y-%m-%d %H:%M:%S} -> "
              f"{telemetry['ts'].iloc[-1]:%H:%M:%S}")


    print(f"\nParsed {len(flights)} flights")

    for info in flights:
        if info["failure_type"] != "none" and info["failure_start_ns"] is None:
            print(f"WARNING: no failure start found for {info['sequence_name']}")

    """with psycopg.connect(DB_DSN) as conn:
        version = conn.execute("SELECT version()").fetchone()[0]
        print(f"Connected: {version}")

        count = conn.execute("SELECT COUNT(*) FROM flights").fetchone()[0]
        print(f"Flights in database: {count}")"""

if __name__ == "__main__":
    main()
 
