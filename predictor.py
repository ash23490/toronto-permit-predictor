import joblib
import numpy as np
from pathlib import Path
from features import engineer_features, model_a_features

BASE_DIR = Path(__file__).resolve().parent

loaded_model = joblib.load(
    BASE_DIR / 'artifacts' / 'permit_model.joblib'
)

def predict_permits(permit_data):
    engineered_data = engineer_features(permit_data)

    selected_features = engineered_data[model_a_features]

    predictions = loaded_model.predict(selected_features)

    return np.clip(predictions, 0, None)