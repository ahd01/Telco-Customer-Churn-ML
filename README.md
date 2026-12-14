# Telco Customer Churn Prediction

An end-to-end machine learning project that trains an XGBoost churn model,
tracks experiments with MLflow, validates data with Great Expectations, and
serves predictions through a FastAPI and Gradio application.

## Project features

- Data loading and validation
- Data preprocessing and feature engineering
- XGBoost model training
- MLflow experiment tracking and model serialization
- FastAPI JSON prediction endpoint
- Gradio web interface
- Docker container deployment
- GitHub Actions Docker image build and push

## Requirements

- Python 3.14
- Docker Desktop, for container deployment
- A virtual environment is recommended

The project dependencies are listed in `requirements.txt`.

## Local setup

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Train the model

The supplied dataset is CSV-formatted even though its filename ends in `.xls`.
Run the training pipeline from the project root:

```bash
python scripts/run_pipeline.py \
  --input data/raw_data/WA_Fn-UseC_-Telco-Customer-Churn.xls \
  --target Churn
```

The pipeline:

1. Loads the dataset.
2. Runs Great Expectations validation.
3. Preprocesses and encodes the data.
4. Saves feature metadata to `artifacts/`.
5. Trains and evaluates an XGBoost model.
6. Logs the model and artifacts to MLflow.

The local MLflow database is `mlflow.db`. The model used by the serving
application is selected from the saved MLflow model artifacts under `mlruns/`.

## Run the application locally

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The application exposes:

- Health endpoint: `http://localhost:8000/`
- API documentation: `http://localhost:8000/docs`
- Gradio interface: `http://localhost:8000/ui`
- Prediction endpoint: `http://localhost:8000/predict`

To test the prediction endpoint:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "tenure": 1,
    "MonthlyCharges": 85.0,
    "TotalCharges": 85.0
  }'
```

Example response:

```json
{"prediction":"Likely to churn"}
```

## Run with Docker

Build the image from the project root:

```bash
docker build -t churn-image:local .
```

Run the container:

```bash
docker run --rm -p 3000:8000 --name churn-image churn-image:local
```

The host-to-container port mapping is:

```text
localhost:3000 -> container port 8000
```

Open:

- `http://localhost:3000/`
- `http://localhost:3000/docs`
- `http://localhost:3000/ui`

To run the container in the background:

```bash
docker run -d --rm -p 3000:8000 --name churn-image churn-image:local
```

View logs:

```bash
docker logs churn-image
```

Stop the container:

```bash
docker stop churn-image
```

Because the run command uses `--rm`, Docker removes the container after it stops.

## Docker Hub workflow

The GitHub Actions workflow in `.github/workflows/ci.yml` builds and pushes
the image to Docker Hub when changes are pushed to `main`.

Configure these GitHub repository secrets:

- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN`

The workflow currently pushes:

```text
anasriad8/telco-fastapi:latest
```

## Model artifact note

The Dockerfile copies the project, and the serving module loads the latest
saved MLflow model under `mlruns/`. Generated model files are ignored by Git,
so a fresh checkout does not automatically contain them.

Before building a local image, run the training pipeline to create the model.
For a reproducible CI or production deployment, store the model artifacts in
a release, artifact registry, or object storage and copy them into the image
during the build.

## Project structure

```text
app/                 FastAPI and Gradio application
artifacts/           Feature metadata and preprocessing artifacts
data/                Raw and generated datasets
mlruns/              MLflow model artifacts
scripts/             Training pipeline entry point
src/data/            Data loading and preprocessing
src/features/        Feature engineering
src/serving/         Inference module
src/utils/           Data validation
dockerfile           Docker image definition
requirements.txt     Python dependencies
```
