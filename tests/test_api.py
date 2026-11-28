
from fastapi.testclient import TestClient
from apps.main import app

client = TestClient(app)


# Sample valid input
valid_input = {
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


# Test 1: Check whether API is running
def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert "message" in response.json()


# Test 2: Check successful prediction
def test_prediction():
    response = client.post("/predict", json=valid_input)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in ["<=50K", ">50K"]
    assert result["predicted_class"] in [0, 1]
    assert "probabilities" in result


# Test 3: Check probability values
def test_prediction_probabilities():
    response = client.post("/predict", json=valid_input)

    result = response.json()
    probabilities = result["probabilities"]

    assert "<=50K" in probabilities
    assert ">50K" in probabilities

    assert 0 <= probabilities["<=50K"] <= 1
    assert 0 <= probabilities[">50K"] <= 1

    assert abs(sum(probabilities.values()) - 1.0) < 0.00001


# Test 4: Check missing input field
def test_missing_field():
    invalid_input = valid_input.copy()
    del invalid_input["age"]

    response = client.post("/predict", json=invalid_input)

    assert response.status_code == 422


# Test 5: Check invalid age
def test_invalid_age():
    invalid_input = valid_input.copy()
    invalid_input["age"] = -5

    response = client.post("/predict", json=invalid_input)

    assert response.status_code == 422


# Test 6: Check unexpected extra field
def test_extra_field():
    invalid_input = valid_input.copy()
    invalid_input["unknown_feature"] = "test"

    response = client.post("/predict", json=invalid_input)

    assert response.status_code == 422
