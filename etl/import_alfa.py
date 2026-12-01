import os
from pathlib import Path

import psycopg

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))

DB_DSN = (
    f"host={os.environ['DB_HOST']} "
    f"port={os.environ.get('DB_PORT', '5432')} "
    f"dbname={os.environ['POSTGRES_DB']} "
    f"user={os.environ['POSTGRES_USER']} "
    f"password={os.environ['POSTGRES_PASSWORD']}"
)

def main():
    folders = sorted(p for p in DATA_DIR.iterdir() if p.is_dir())
    print(f"Found {len(folders)} flight folders in {DATA_DIR}")

    with psycopg.connect(DB_DSN) as conn:
        version = conn.execute("SELECT version()").fetchone()[0]
        print(f"Connected: {version}")

        count = conn.execute("SELECT COUNT(*) FROM flights").fetchone()[0]
        print(f"Flights in database: {count}")

if __name__ == "__main__":
    main()
 
