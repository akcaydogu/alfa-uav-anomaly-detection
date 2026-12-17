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

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows / macOS)
  or Docker Engine + Docker Compose v2 (Linux). Check with `docker compose version`.
- Git
- The ALFA dataset (see step 2)

### 1. Clone

```bash
git clone https://github.com/akcaydogu/alfa-uav-anomaly-detection.git
cd alfa-uav-anomaly-detection
```

> **Windows:** clone with `git clone -c core.autocrlf=input ...` so that files keep
> Linux line endings inside the containers.

### 2. Get the data

Download `processed.zip` from [the ALFA dataset page](https://doi.org/10.1184/R1/12707963)
and extract it into a `processed/` folder in the project root:

```
alfa-uav-anomaly-detection/
├── processed/
│   ├── carbonZ_2018-07-18-12-10-11_no_ground_truth/
│   ├── carbonZ_2018-07-18-15-53-31_1_engine_failure/
│   └── ...                       # 47 flight folders
├── docker-compose.yml
└── ...
```

The data is not part of this repository (it is ~1 GB and owned by CMU AirLab).

### 3. Configure

```bash
cp .env.example .env              # Windows PowerShell: Copy-Item .env.example .env
```

| Variable | Default | Used by |
|---|---|---|
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | `admin` / `admin` / `alfa` | all services |
| `PGADMIN_EMAIL` / `PGADMIN_PASSWORD` | `admin@example.com` / `admin` | pgAdmin login |
| `ALFA_PATH` | `./processed` | ETL (mounted read-only at `/data`) |

### 4. Run

The services are split into **profiles**: long-running services start with a plain
`docker compose up`, one-off jobs and optional tools only start when their profile is
requested.

| Service | Profile | Type | Port | Description |
|---|---|---|---|---|
| `db` | – (always) | long-running | 5432 | PostgreSQL 19 |
| `backend` | – (always) | long-running | 5000 | Flask API + dashboard |
| `etl` | `etl` | one-off job | – | Loads CSV files into PostgreSQL |
| `ml` | `ml` | one-off job | – | Trains models, writes results to PostgreSQL |
| `pgadmin` | `tools` | long-running | 5050 | Database admin UI (optional) |

Run these **in order** the first time:

```bash
# 1. Database + dashboard
docker compose up -d --build

# 2. Load the data (about 1 minute)
#    expected: "Loaded 46 flights, 91024 telemetry rows"
docker compose --profile etl run --rm --build etl

# 3. Train the models and store predictions (about 1 minute)
docker compose --profile ml run --rm --build ml

# 4. (optional) pgAdmin
docker compose --profile tools up -d pgadmin
```

### 5. Open

| URL | What |
|---|---|
| http://localhost:5000 | Dashboard |
| http://localhost:5000/api/health | API health check |
| http://localhost:5050 | pgAdmin (log in with `PGADMIN_EMAIL` / `PGADMIN_PASSWORD`) |

To connect pgAdmin to the database: **Servers → Register → Server**, then on the
*Connection* tab use host **`db`** (the Compose service name, *not* `localhost`),
port `5432`, database `alfa`, and the PostgreSQL user and password from `.env`.

### Everyday commands

```bash
docker compose --profile tools ps        # list running services
docker compose logs -f backend           # follow the logs of a service
docker compose down                      # stop everything (data is kept)
docker compose up -d                     # start again
docker compose exec db psql -U admin -d alfa   # SQL shell
```

### Reset

```bash
docker compose --profile tools down -v   # removes containers AND volumes: all data is lost
```

`db/init.sql` runs only when the database volume is empty, so after changing the
schema run the reset above and repeat steps 1–3.

### Troubleshooting

| Problem | Fix |
|---|---|
| `port is already allocated` on 5432 | Another PostgreSQL is running on the host. Change `"5432:5432"` to `"5433:5432"` in `docker-compose.yml` (containers still use `db:5432`). |
| `no such service: pgadmin` / `etl` / `ml` | Add the profile flag, e.g. `--profile tools`. |
| ETL prints `Found 0 flight folders` | `processed/` is missing or nested twice (`processed/processed/...`). |
| pgAdmin: `failed to resolve host 'db'` or connection refused on `localhost` | Start pgAdmin from this Compose file and use host `db`. |
| Dashboard shows no model runs | Run step 3 (ML). Re-running ETL clears old predictions, so run ML after every ETL run. |

## Project structure

```
.
├── docker-compose.yml       # all services and profiles
├── .env.example             # configuration template (copy to .env)
├── db/
│   └── init.sql             # database schema (runs on first start)
├── etl/
│   ├── Dockerfile
│   └── import_alfa.py       # CSV -> PostgreSQL
├── ml/
│   ├── Dockerfile
│   └── train.py             # PostgreSQL -> models -> PostgreSQL
├── backend/
│   ├── Dockerfile
│   ├── app.py               # REST API (Flask + gunicorn)
│   └── static/
│       ├── index.html       # dashboard
│       └── chart.umd.min.js # Chart.js (bundled, works offline)
└── docs/                    # diagram images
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
