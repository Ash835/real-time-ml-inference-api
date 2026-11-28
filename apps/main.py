
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field


# Initialize FastAPI
app = FastAPI(
    title="Adult Census Income Prediction API",
    description="Real-time income prediction using a trained XGBoost pipeline.",
    version="1.0.0"
)


# Load the trained ML pipeline
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "model"
    / "champion_model.joblib"
)

model = joblib.load(MODEL_PATH)


# Define the input data schema
class PredictionInput(BaseModel):
    age: int = Field(gt=0)
    workclass: str
    fnlwgt: int = Field(gt=0)
    education: str
    education_num: int = Field(gt=0)
    marital_status: str
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: int = Field(ge=0)
    capital_loss: int = Field(ge=0)
    hours_per_week: int = Field(gt=0)
    native_country: str

    model_config = {"extra": "forbid"}


# Define the prediction response
class PredictionOutput(BaseModel):
    prediction: str
    predicted_class: int
    probabilities: dict[str, float]


# Health-check endpoint
@app.get("/")
def home():
    return {
        "message": "Adult Census Income Prediction API is running!"
    }


# Prediction endpoint
@app.post("/predict", response_model=PredictionOutput)
def predict(data: PredictionInput):

    # Convert input JSON into a DataFrame
    input_data = pd.DataFrame([{
        "age": data.age,
        "workclass": data.workclass,
        "fnlwgt": data.fnlwgt,
        "education": data.education,
        "education-num": data.education_num,
        "marital-status": data.marital_status,
        "occupation": data.occupation,
        "relationship": data.relationship,
        "race": data.race,
        "sex": data.sex,
        "capital-gain": data.capital_gain,
        "capital-loss": data.capital_loss,
        "hours-per-week": data.hours_per_week,
        "native-country": data.native_country
    }])

    # Generate prediction and probabilities
    predicted_class = int(model.predict(input_data)[0])
    probability_values = model.predict_proba(input_data)[0]

    # Map encoded classes to readable labels
    class_labels = {
        0: "<=50K",
        1: ">50K"
    }

    probabilities = {
        class_labels[int(class_value)]: round(float(probability), 6)
        for class_value, probability in zip(
            model.classes_, probability_values
        )
    }

    return {
        "prediction": class_labels[predicted_class],
        "predicted_class": predicted_class,
        "probabilities": probabilities
    }
