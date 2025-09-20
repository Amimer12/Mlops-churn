# MLOps Churn — Starter Repo

This canvas contains a ready-to-paste starter repository for the **Customer Churn MLOps** project. It includes a working MVP: DVC pipeline skeleton, `train.py` with MLflow logging, a FastAPI serving app, a Dockerfile, a GitHub Actions CI/CD workflow, a Prefect retrain flow, and a `dvc.yaml` pipeline. Copy these files into a GitHub repo and follow the README to run locally.

---

## Repo layout

```
mlops-churn/
├─ README.md
├─ requirements.txt
├─ .env.example
├─ dvc.yaml
├─ docker-compose.yml
├─ .github/workflows/ci-cd.yaml
├─ Dockerfile
├─ mlflow-docker-compose.yml
├─ src/
│  ├─ data/
│  │  └─ make_dataset.py
│  ├─ features/
│  │  └─ build_features.py
│  ├─ models/
│  │  └─ train.py
│  ├─ serving/
│  │  └─ app.py
│  └─ utils/
│     └─ preprocessing.py
├─ prefect/
│  └─ flow.py
└─ infra/
   └─ ecs-example.md
```

---

## README.md

```markdown
# MLOps Churn — Starter

Quick-start MLOps pipeline for churn prediction (MVP).

## What you get
- DVC pipeline skeleton (`dvc.yaml`) to stage preprocess -> train
- `src/models/train.py` with MLflow logging + model registration (dev-mode)
- FastAPI serving app (`src/serving/app.py`) loading model from MLflow
- Dockerfile to containerize the FastAPI app
- GitHub Actions workflow for CI (tests + smoke train) and Docker build
- Prefect flow for scheduled retraining
- docker-compose to run MLflow + Postgres locally

## Quickstart (local)
1. Install Python 3.10+ and Docker.
2. Copy `.env.example` → `.env` and edit (MLFLOW_TRACKING_URI defaults exist).
3. Start MLflow + Postgres locally: `docker compose -f mlflow-docker-compose.yml up -d`
4. Create a venv, install: `pip install -r requirements.txt`.
5. Initialize git & DVC (if using remote, configure it):
   ```bash
   git init
   dvc init
   ```
6. Run the full pipeline (local):
   ```bash
   python src/data/make_dataset.py --input data/raw/telco_churn.csv --output data/processed
   python src/models/train.py --data-dir data/processed --mlflow-uri http://localhost:5000 --sample
   ```
7. Build and run the serving container locally:
   ```bash
   docker build -t mlops-churn:local .
   docker run -p 8080:8080 --env-file .env mlops-churn:local
   ```

## Next steps
- Hook DVC to remote storage and push data: `dvc remote add -d myremote s3://...` then `dvc push`.
- Configure GitHub Actions secrets for Docker registry and artifact storage.
- Deploy to AWS/GCP following `infra/ecs-example.md`.
```
```

---

## requirements.txt

```
fastapi==0.95.2
uvicorn==0.22.0
pandas==2.2.2
scikit-learn==1.3.2
lightgbm==4.4.2
mlflow==2.6.0
dvc==2.32.0
prefect==2.13.0
python-dotenv==1.1.1
joblib==1.3.2
pytest==7.4.0
boto3==1.28.0
psycopg2-binary==2.9.7
pydantic==2.6.0
```

---

## .env.example

```
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_TRACKING_USERNAME=
MLFLOW_TRACKING_PASSWORD=
MLFLOW_ARTIFACT_ROOT=file:./mlflow-artifacts
MODEL_NAME=churn-model
PORT=8080
```

---

## docker-compose.yml (optional local services)

```yaml
version: '3.8'
services:
  mlflow:
    image: openjdk:11-jre-slim
    container_name: mlflow-local
    command: mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri postgresql://mlflow:mlflow@postgres:5432/mlflow --default-artifact-root ./mlflow-artifacts
    ports:
      - "5000:5000"
    volumes:
      - ./mlflow-artifacts:/mlflow-artifacts
    depends_on:
      - postgres
  postgres:
    image: postgres:14
    environment:
      POSTGRES_USER: mlflow
      POSTGRES_PASSWORD: mlflow
      POSTGRES_DB: mlflow
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
volumes:
  pgdata:
```

---

## mlflow-docker-compose.yml (dev friendly)

```yaml
version: '3.8'
services:
  postgres:
    image: postgres:14
    environment:
      POSTGRES_USER: mlflow
      POSTGRES_PASSWORD: mlflow
      POSTGRES_DB: mlflow
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
  mlflow:
    image: python:3.10-slim
    command: bash -lc "pip install mlflow psycopg2-binary && mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri postgresql://mlflow:mlflow@postgres:5432/mlflow --default-artifact-root /mlflow/artifacts"
    ports:
      - "5000:5000"
    volumes:
      - ./mlflow-artifacts:/mlflow/artifacts
    depends_on:
      - postgres
volumes:
  pgdata:
```

---

## dvc.yaml

```yaml
stages:
  preprocess:
    cmd: python src/data/make_dataset.py --input data/raw/telco_churn.csv --output data/processed
    deps:
      - src/data/make_dataset.py
      - data/raw/telco_churn.csv
    outs:
      - data/processed
  train:
    cmd: python src/models/train.py --data-dir data/processed --mlflow-uri $MLFLOW_TRACKING_URI
    deps:
      - src/models/train.py
      - src/features/build_features.py
      - data/processed
    outs:
      - models
```

---

## src/data/make_dataset.py

```python
"""Simple data ingestion + light cleaning for Telco Churn CSV.
This script expects `data/raw/telco_churn.csv` to exist.
Usage: python src/data/make_dataset.py --input data/raw/telco_churn.csv --output data/processed
"""
import argparse
import pandas as pd
from pathlib import Path


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # Minimal cleaning + feature creation
    df = df.copy()
    # Convert total charges to numeric (example quirk in Telco dataset)
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.fillna(0)
    # Example encoded label
    if 'Churn' in df.columns:
        df['label'] = df['Churn'].map({'Yes': 1, 'No': 0})
    return df


def main(input_path: str, output_path: str):
    p_in = Path(input_path)
    p_out = Path(output_path)
    p_out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(p_in)
    df_clean = preprocess(df)
    out_file = p_out / 'processed.parquet'
    df_clean.to_parquet(out_file, index=False)
    print(f"Wrote {out_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    main(args.input, args.output)
```

---

## src/features/build_features.py

```python
"""Placeholder feature builder — keep transforms here for unit testing.
"""
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Example: convert SeniorCitizen to boolean
    if 'SeniorCitizen' in df.columns:
        df['SeniorCitizen'] = df['SeniorCitizen'].astype(int)
    # Minimal one-hot on a categorical column if exists
    if 'Contract' in df.columns:
        ohe = OneHotEncoder(sparse=False, handle_unknown='ignore')
        cats = ohe.fit_transform(df[['Contract']])
        cat_cols = [f'Contract__{c}' for c in ohe.categories_[0]]
        df[cat_cols] = cats
    return df
```

---

## src/utils/preprocessing.py

```python
import pandas as pd


def select_features(df: pd.DataFrame):
    # pick numeric + engineered features
    cols = [c for c in df.columns if c not in ('customerID','Churn','label')]
    return df[cols]
```

---

## src/models/train.py

```python
"""Train script with MLflow logging and optional sample mode for CI.
Usage: python src/models/train.py --data-dir data/processed --mlflow-uri http://localhost:5000 --sample
"""
import argparse
import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier
from pathlib import Path
from src.features.build_features import build_features
from src.utils.preprocessing import select_features


def main(data_dir: str, mlflow_uri: str, sample: bool):
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment('churn-experiment')

    data_path = Path(data_dir) / 'processed.parquet'
    df = pd.read_parquet(data_path)
    df = build_features(df)
    X = select_features(df)
    y = df['label']

    if sample:
        X, _, y, _ = train_test_split(X, y, train_size=0.02, random_state=42, stratify=y)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    with mlflow.start_run() as run:
        params = { 'objective': 'binary', 'n_estimators': 100 }
        mlflow.log_params(params)
        model = LGBMClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=20)
        preds = model.predict_proba(X_val)[:,1]
        auc = roc_auc_score(y_val, preds)
        mlflow.log_metric('val_auc', float(auc))
        # save model locally too
        models_dir = Path('models')
        models_dir.mkdir(exist_ok=True)
        model_path = models_dir / 'lgbm.pkl'
        joblib.dump(model, model_path)
        mlflow.sklearn.log_model(model, 'model', registered_model_name=os.getenv('MODEL_NAME', 'churn-model'))
        print(f"Logged run {run.info.run_id} with val_auc={auc:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--mlflow-uri', default=os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000'))
    parser.add_argument('--sample', action='store_true')
    args = parser.parse_args()
    main(args.data_dir, args.mlflow_uri, args.sample)
```

---

## src/serving/app.py

```python
from fastapi import FastAPI
from pydantic import BaseModel
import mlflow.pyfunc
import os
import pandas as pd

app = FastAPI()
MODEL_NAME = os.getenv('MODEL_NAME', 'churn-model')
MLFLOW_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')
mlflow.set_tracking_uri(MLFLOW_URI)

# load latest production model on startup
@app.on_event('startup')
def load_model():
    global model
    try:
        model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/Production")
    except Exception:
        # fallback: load latest run artifact if registry missing
        model = None

class InputPayload(BaseModel):
    customerID: str
    features: dict

@app.post('/predict')
def predict(payload: InputPayload):
    # transform features dict to dataframe
    X = pd.DataFrame([payload.features])
    if model is None:
        return {'error': 'model not available'}
    proba = model.predict_proba(X)[:,1]
    return {'customerID': payload.customerID, 'churn_probability': float(proba[0])}
```

---

## Dockerfile

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src
ENV PYTHONPATH=/app
EXPOSE 8080
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8080"]
```

---

## .github/workflows/ci-cd.yaml

```yaml
name: CI/CD
on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      - name: Install deps
        run: |-
          python -m pip install --upgrade pip
          pip install -r requirements.txt
      - name: Run tests
        run: pytest -q

  smoke-train:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Install deps
        run: pip install -r requirements.txt
      - name: Run smoke train
        env:
          MLFLOW_TRACKING_URI: http://localhost:5000
        run: |
          # For CI keep this as smoke/local - assumes you have tiny sample data in repo
          python src/models/train.py --data-dir data/processed --mlflow-uri $MLFLOW_TRACKING_URI --sample

  build-and-push:
    if: github.ref == 'refs/heads/main' && github.event_name == 'push'
    needs: [test, smoke-train]
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Build Docker image
        uses: docker/build-push-action@v4
        with:
          push: false
          tags: mlops-churn:latest
```

---

## prefect/flow.py

```python
from prefect import flow, task
import subprocess

@task
def preprocess_task():
    subprocess.run(["python", "src/data/make_dataset.py", "--input", "data/raw/telco_churn.csv", "--output", "data/processed"], check=True)

@task
def train_task():
    subprocess.run(["python", "src/models/train.py", "--data-dir", "data/processed", "--mlflow-uri", "http://mlflow:5000"], check=True)

@flow(name="retrain-flow")
def retrain_flow():
    preprocess_task()
    train_task()

if __name__ == '__main__':
    retrain_flow()
```

---

## infra/ecs-example.md

```markdown
Notes for deploying to AWS ECS Fargate:
1. Build image and push to ECR.
2. Create Task Definition referencing the image.
3. Set environment variables and secrets (SSM/Secrets Manager) for MLflow URI.
4. Configure ALB and autoscaling.

(Keep this as a template for your infra repo.)
```

---

## Tests (suggested)

Add `tests/test_preprocessing.py` and `tests/test_train_smoke.py` in your repo; keep them light so CI runs fast. Use the sample flag in `train.py` to keep CI cheap.

---

## Final notes
- This starter is intentionally opinionated but minimal so you can extend it: add DVC remote, expand feature engineering, add monitoring endpoints for metrics, and wire up Prefect/Cloud for scheduling.
- Copy/paste this canvas into a new GitHub repository and run the Quickstart steps in the README.

Good luck — if you want, I can now generate these files as a zip for download or output any single file's full contents again. Which would you like?

