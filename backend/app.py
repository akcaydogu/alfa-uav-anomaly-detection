import os

import psycopg
from flask import Flask, abort, jsonify
from psycopg.rows import dict_row

DB_DSN = (
    f"host={os.environ['DB_HOST']} "
    f"port={os.environ.get('DB_PORT', '5432')} "
    f"dbname={os.environ['POSTGRES_DB']} "
    f"user={os.environ['POSTGRES_USER']} "
    f"password={os.environ['POSTGRES_PASSWORD']}"
)

app = Flask(__name__, static_folder="static", static_url_path="")


def query(sql, params=None):
    """Runs a query and returns rows as a list of dicts."""
    with psycopg.connect(DB_DSN, row_factory=dict_row) as conn:
        return conn.execute(sql, params).fetchall()


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/health")
def health():
    query("SELECT 1")
    return jsonify(status="ok")


@app.get("/api/runs")
def runs():
    rows = query("""
        SELECT run_id, algorithm, params,
               accuracy, precision_score, recall_score, f1_score,
               cardinality(train_flights) AS train_count,
               cardinality(test_flights)  AS test_count,
               created_at
        FROM model_runs
        ORDER BY run_id DESC
    """)
    return jsonify(rows)


@app.get("/api/runs/<int:run_id>/flights")
def run_flights(run_id):
    rows = query("""
        SELECT f.flight_id, f.sequence_name, f.failure_type, f.failed_surface,
               f.duration_s, f.sample_count
        FROM flights f
        JOIN model_runs r ON f.flight_id = ANY(r.test_flights)
        WHERE r.run_id = %s
        ORDER BY f.flight_id
    """, (run_id,))
    return jsonify(rows)


@app.get("/api/runs/<int:run_id>/flights/<int:flight_id>/telemetry")
def flight_telemetry(run_id, flight_id):
    rows = query("""
        SELECT t.t_rel, t.roll_cmd, t.roll_meas, t.throttle, t.alt_error,
               t.is_failure, p.score, p.predicted
        FROM telemetry t
        LEFT JOIN predictions p
               ON p.telemetry_id = t.id AND p.run_id = %s
        WHERE t.flight_id = %s
        ORDER BY t.t_rel
    """, (run_id, flight_id))
    if not rows:
        abort(404)
    return jsonify(rows)


@app.get("/api/runs/<int:run_id>/by-failure-type")
def by_failure_type(run_id):
    rows = query("""
        SELECT f.failure_type,
               COUNT(*) FILTER (WHERE t.is_failure) AS failure_rows,
               (AVG(p.predicted::int) FILTER (WHERE t.is_failure))::float     AS recall,
               (AVG(p.predicted::int) FILTER (WHERE NOT t.is_failure))::float AS false_alarm_rate
        FROM predictions p
        JOIN telemetry t ON t.id = p.telemetry_id
        JOIN flights   f ON f.flight_id = t.flight_id
        WHERE p.run_id = %s
        GROUP BY f.failure_type
        ORDER BY failure_rows DESC
    """, (run_id,))
    return jsonify(rows)
