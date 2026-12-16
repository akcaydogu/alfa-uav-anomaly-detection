import os

import pandas as pd
import psycopg
from psycopg.types.json import Jsonb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                            precision_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DB_DSN = (
    f"host={os.environ['DB_HOST']} "
    f"port={os.environ.get('DB_PORT', '5432')} "
    f"dbname={os.environ['POSTGRES_DB']} "
    f"user={os.environ['POSTGRES_USER']} "
    f"password={os.environ['POSTGRES_PASSWORD']}"
)

QUERY = """
    SELECT id, flight_id,
           roll_cmd, roll_meas, pitch_cmd, pitch_meas,
           yaw_cmd, yaw_meas, airspeed_cmd, airspeed_meas,
           alt_error, aspd_error, xtrack_error,
           vel_x, vel_y, vel_z,
           throttle, groundspeed, climb, rel_alt,
           is_failure
    FROM telemetry
    ORDER BY flight_id, ts
"""

SENSOR_COLUMNS = [
    "roll_cmd", "roll_meas", "pitch_cmd", "pitch_meas",
    "yaw_cmd", "yaw_meas", "airspeed_cmd", "airspeed_meas",
    "alt_error", "aspd_error", "xtrack_error",
    "vel_x", "vel_y", "vel_z",
    "throttle", "groundspeed", "climb", "rel_alt",
]

ERROR_COLUMNS = ["roll_err", "pitch_err", "yaw_err", "airspeed_err"]
ROLLING_COLUMNS = ["roll_err", "pitch_err", "airspeed_err", "climb", "throttle"]
WINDOW = 25  # ~1 second at 25 Hz

MODELS = {
    "RandomForest": (RandomForestClassifier,
                     {"n_estimators": 200, "class_weight": "balanced",
                      "n_jobs": -1, "random_state": 42}),
    "LogisticRegression": (LogisticRegression,
                           {"max_iter": 1000, "class_weight": "balanced"}),
    "kNN": (KNeighborsClassifier, {"n_neighbors": 15}),
}


def load_data(conn):
    with conn.cursor() as cur:
        cur.execute(QUERY)
        columns = [d.name for d in cur.description]
        rows = cur.fetchall()
    df = pd.DataFrame(rows, columns=columns)
    df[SENSOR_COLUMNS] = df[SENSOR_COLUMNS].astype(float)
    return df


def add_features(df):
    # Commanded - measured: the autopilot can no longer follow its own target
    df["roll_err"] = df["roll_cmd"] - df["roll_meas"]
    df["pitch_err"] = df["pitch_cmd"] - df["pitch_meas"]
    df["yaw_err"] = (df["yaw_cmd"] - df["yaw_meas"] + 180) % 360 - 180
    df["airspeed_err"] = df["airspeed_cmd"] - df["airspeed_meas"]

    # 1-second rolling statistics, computed per flight and only from the past
    by_flight = df.groupby("flight_id")
    for col in ROLLING_COLUMNS:
        rolled = by_flight[col].rolling(WINDOW, min_periods=1)
        df[f"{col}_mean1s"] = rolled.mean().reset_index(level=0, drop=True)
        df[f"{col}_std1s"] = rolled.std().reset_index(level=0, drop=True)
    return df


def feature_columns():
    rolling = [f"{c}_{s}1s" for c in ROLLING_COLUMNS for s in ("mean", "std")]
    return SENSOR_COLUMNS + ERROR_COLUMNS + rolling


def save_run(conn, name, params, train_ids, test_ids, metrics):
    row = conn.execute(
        """
        INSERT INTO model_runs (algorithm, params, train_flights, test_flights,
                                accuracy, precision_score, recall_score, f1_score)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING run_id
        """,
        (name, Jsonb(params), train_ids, test_ids,
         metrics["accuracy"], metrics["precision"],
         metrics["recall"], metrics["f1"]),
    ).fetchone()
    return row[0]


def save_predictions(conn, run_id, telemetry_ids, predicted, scores):
    with conn.cursor() as cur:
        with cur.copy("COPY predictions (run_id, telemetry_id, predicted, score) "
                      "FROM STDIN") as copy:
            for tid, pred, score in zip(telemetry_ids.tolist(),
                                        predicted.tolist(), scores.tolist()):
                copy.write_row((run_id, tid, pred, score))


def main():
    with psycopg.connect(DB_DSN, autocommit=True) as conn:
        df = load_data(conn)
        print(f"Loaded {len(df)} rows from {df['flight_id'].nunique()} flights")

        df = add_features(df)
        features = feature_columns()
        X, y, groups = df[features], df["is_failure"], df["flight_id"]

        # Split by FLIGHT, not by row: no flight appears in both sets
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        train_idx, test_idx = next(splitter.split(X, y, groups))
        train_ids = sorted(int(i) for i in groups.iloc[train_idx].unique())
        test_ids = sorted(int(i) for i in groups.iloc[test_idx].unique())
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        print(f"Train: {len(train_ids)} flights, {len(train_idx)} rows, "
              f"failure={y_train.mean():.1%}")
        print(f"Test:  {len(test_ids)} flights, {len(test_idx)} rows, "
              f"failure={y_test.mean():.1%}\n")

        for name, (model_class, params) in MODELS.items():
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                model_class(**params),
            )
            model.fit(X.iloc[train_idx], y_train)

            predicted = model.predict(X.iloc[test_idx])
            scores = model.predict_proba(X.iloc[test_idx])[:, 1]

            metrics = {
                "accuracy": accuracy_score(y_test, predicted),
                "precision": precision_score(y_test, predicted, zero_division=0),
                "recall": recall_score(y_test, predicted, zero_division=0),
                "f1": f1_score(y_test, predicted, zero_division=0),
            }

            with conn.transaction():
                run_id = save_run(conn, name, params, train_ids, test_ids,
                                  {k: float(v) for k, v in metrics.items()})
                save_predictions(conn, run_id, df["id"].iloc[test_idx],
                                 predicted, scores)

            print(f"[run {run_id}] {name:<20} "
                  f"acc={metrics['accuracy']:.3f} prec={metrics['precision']:.3f} "
                  f"rec={metrics['recall']:.3f} f1={metrics['f1']:.3f}")
            print(f"  confusion matrix [[TN FP] [FN TP]]:\n"
                  f"  {confusion_matrix(y_test, predicted).tolist()}")

            if name == "RandomForest":
                importances = pd.Series(model[-1].feature_importances_, index=features)
                print("  top features:")
                for feat, imp in importances.nlargest(8).items():
                    print(f"    {feat:<22} {imp:.3f}")
            print()


if __name__ == "__main__":
    main()
