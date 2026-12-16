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

SKIP_SUFFIX = "no_ground_truth"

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

        start = info["failure_start_ns"] or "-"
        print(f"{info['failure_type']:<30} {info['failed_surface']:<16} "
              f"emr={str(info['emr_traj']):<5} start={start}")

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
 
