# ALFA UAV Anomaly Detection

End-to-end anomaly detection on real UAV flight logs: raw CSV logs are loaded into
**PostgreSQL**, a **scikit-learn** model is trained on data queried from the database,
its predictions are written back to the database, and a **Flask** dashboard visualizes
the results. Every component runs in **Docker**.

Dataset: [ALFA – AirLab Failure and Anomaly Dataset](https://theairlab.org/alfa-dataset/)
(Carnegie Mellon University) – 47 autonomous flights of a fixed-wing UAV with engine,
rudder, aileron and elevator failures.

## End-to-end workflow

```mermaid
flowchart LR
    A["ALFA dataset<br/>47 flight folders<br/>~34 CSV files each"] --> B

    subgraph ETL ["etl container"]
        B["Extract<br/>read 8 topic CSVs"] --> C["Transform<br/>merge_asof alignment<br/>labels from failure_status"]
        C --> D["Load<br/>COPY into PostgreSQL"]
    end

    D --> DB[("PostgreSQL<br/>flights, telemetry")]

    subgraph ML ["ml container"]
        E["SQL query"] --> F["Feature engineering<br/>cmd - meas errors<br/>1 s rolling stats"]
        F --> G["Train / test split<br/>by flight"]
        G --> H["Random Forest<br/>Logistic Regression<br/>kNN"]
    end

    DB --> E
    H -- "metrics" --> R[("PostgreSQL<br/>model_runs")]
    H -- "predictions + scores" --> P[("PostgreSQL<br/>predictions")]

    subgraph WEB ["backend container"]
        I["Flask REST API<br/>gunicorn"] --> J["Dashboard<br/>HTML + Chart.js"]
    end

    DB --> I
    R --> I
    P --> I
    J --> U(["User"])
```

## Request flow

```mermaid
sequenceDiagram
    actor User
    participant Browser as Dashboard (Chart.js)
    participant API as Flask API
    participant DB as PostgreSQL

    User->>Browser: open http://localhost:5000
    Browser->>API: GET /api/runs
    API->>DB: SELECT ... FROM model_runs
    DB-->>API: metrics
    API-->>Browser: JSON
    User->>Browser: click a test flight
    Browser->>API: GET /api/runs/1/flights/5/telemetry
    API->>DB: telemetry LEFT JOIN predictions
    DB-->>API: rows
    API-->>Browser: JSON
    Browser-->>User: failure probability vs. ground truth chart
```

## Database schema

```mermaid
erDiagram
    flights ||--o{ telemetry : has
    telemetry ||--o{ predictions : "predicted in"
    model_runs ||--o{ predictions : produces

    flights {
        int flight_id PK
        text sequence_name UK
        text failure_type
        text failed_surface
        bool emr_traj
        timestamptz failure_start_time
        real duration_s
        int sample_count
    }
    telemetry {
        bigint id PK
        int flight_id FK
        timestamptz ts
        real t_rel
        real roll_cmd
        real roll_meas
        real throttle
        real alt_error
        bool is_failure
    }
    model_runs {
        int run_id PK
        text algorithm
        jsonb params
        int_array train_flights
        int_array test_flights
        real f1_score
    }
    predictions {
        bigint id PK
        int run_id FK
        bigint telemetry_id FK
        bool predicted
        real score
    }
```

The full schema is in [`db/init.sql`](db/init.sql).

## Tech stack

| Layer | Technology |
|---|---|
| Database | PostgreSQL 19 |
| ETL | Python 3.12, pandas, psycopg 3 (`COPY` bulk load) |
| Machine learning | scikit-learn (Random Forest, Logistic Regression, kNN) |
| API | Flask + gunicorn |
| Frontend | HTML + Chart.js |
| Deployment | Docker, Docker Compose |

## Quick start

**1. Download the data.** Download `processed.zip` from
[the ALFA dataset page](https://doi.org/10.1184/R1/12707963) and extract it into
a `processed/` folder in the project root.

**2. Configure.**

```bash
cp .env.example .env    # edit the password if you like
```

**3. Start the database and the dashboard.**

```bash
docker compose up -d --build
```

**4. Load the data (ETL) and train the models.**

```bash
docker compose --profile etl run --rm --build etl
docker compose --profile ml  run --rm --build ml
```

**5. Open** http://localhost:5000

## Project structure

```
.
├── docker-compose.yml
├── .env.example
├── db/init.sql            # database schema
├── etl/import_alfa.py     # CSV -> PostgreSQL
├── ml/train.py            # PostgreSQL -> model -> PostgreSQL
└── backend/
    ├── app.py             # REST API
    └── static/index.html  # dashboard
```

## API

| Endpoint | Description |
|---|---|
| `GET /api/health` | Database connectivity check |
| `GET /api/runs` | All model runs with metrics |
| `GET /api/runs/<run_id>/flights` | Test flights of a run |
| `GET /api/runs/<run_id>/flights/<flight_id>/telemetry` | Telemetry with predictions |
| `GET /api/runs/<run_id>/by-failure-type` | Recall and false-alarm rate per failure type |

## Results

Test set: 12 flights (23,209 rows, 13.8 % failure), split **by flight** so that no
flight appears in both training and test data.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest | 0.939 | **0.955** | 0.587 | **0.727** |
| Logistic Regression | 0.783 | 0.367 | **0.791** | 0.501 |
| kNN | 0.922 | 0.724 | 0.702 | 0.713 |

Random Forest by failure type: engine recall **98.2 %**, both ailerons 16.7 %,
rudder 0 %, false-alarm rate on no-failure flights 2.2 %.

## Findings and limitations

- **Engine failures are detected almost instantly** because in ALFA they are created
  by cutting the throttle, so `throttle` drops to 0. The model learned how the failure
  was *injected*, which may not generalize to real engine failures.
- **Control-surface failures are mostly missed.** The predicted probability rises
  but stays below the 0.5 threshold; there are also few such flights for training.
- **Absolute timestamps are unreliable:** some flights overlap in time although their
  sensor values are unrelated (unsynchronized clock), so `ts` is not used as a feature.
- Accuracy is misleading on this imbalanced data (a model that always says
  "no failure" would reach 86 %), so precision, recall and F1 are reported.

**Possible improvements:** tune the decision threshold using the stored scores,
add servo outputs (`mavros-rc-out`) as features, use `GroupKFold` cross-validation,
and measure detection delay instead of row-level metrics.

## Reference

A. Keipour, M. Mousaei, S. Scherer, "ALFA: A Dataset for UAV Fault and Anomaly
Detection," *The International Journal of Robotics Research*, vol. 40, no. 2–3,
pp. 515–520, 2021.
