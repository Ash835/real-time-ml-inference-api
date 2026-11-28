# Real-Time ML Inference REST API

A machine learning inference API built using **FastAPI** and **Docker** to serve predictions from a trained XGBoost model.

## Project Overview

This project converts a previously trained Adult Census Income Classification model into a REST API. Users can submit demographic and employment-related information and receive an income prediction along with prediction probabilities.

## Technologies Used

- Python
- FastAPI
- Scikit-learn
- XGBoost
- Pandas
- Joblib
- Pytest
- Docker

## Model Information

- **Model:** XGBoost Classification Pipeline
- **Dataset:** Adult Census Income Dataset
- **Prediction Classes:**
  - `<=50K`
  - `>50K`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Checks API status |
| POST | `/predict` | Generates an income prediction |
| GET | `/docs` | Interactive Swagger API documentation |

## Sample Prediction Input

```json
{
  "age": 39,
  "workclass": "Private",
  "fnlwgt": 77516,
  "education": "Bachelors",
  "education_num": 13,
  "marital_status": "Married-civ-spouse",
  "occupation": "Exec-managerial",
  "relationship": "Husband",
  "race": "White",
  "sex": "Male",
  "capital_gain": 0,
  "capital_loss": 0,
  "hours_per_week": 40,
  "native_country": "United-States"
}
```

## Sample Prediction Output

```json
{
  "prediction": ">50K",
  "predicted_class": 1,
  "probabilities": {
    "<=50K": 0.340507,
    ">50K": 0.659493
  }
}
```

## Running Locally

1. Clone the repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the API:

```bash
python -m uvicorn apps.main:app --reload
```

4. Open `http://127.0.0.1:8000/docs` to access Swagger UI.

## Running with Docker

Build the Docker image:

```bash
docker build -t ml-inference-api .
```

Run the container:

```bash
docker run -d -p 8000:8000 --name ml-api-container ml-inference-api
```

Open `http://localhost:8000/docs` to test the API.

## Running Tests

```bash
python -m pytest -v
```

**Test Results:** 6 tests passed successfully.

## Project Structure

```text
real-time-ml-inference-api/
├── apps/
│   ├── __init__.py
│   └── main.py
├── model/
│   └── champion_model.joblib
├── tests/
│   ├── __init__.py
│   └── test_api.py
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```

## Note

This project demonstrates model deployment, REST API development, input validation, automated testing, and Docker-based containerization.