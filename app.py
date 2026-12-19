from flask import Flask, jsonify, request, render_template
import logging
import numpy as np
import pandas as pd
import json
import joblib

from pathlib import Path
from sklearn.preprocessing import OneHotEncoder
from predictor import predict_permits
from features import engineer_features


# Initialize Flask
app = Flask(__name__)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


# Required input columns
input_columns = [
    'PERMIT_TYPE',
    'STRUCTURE_TYPE',
    'WORK',
    'POSTAL',
    'WARD_GRID',
    'CURRENT_USE',
    'PROPOSED_USE',
    'EST_CONST_COST',
    'APPLICATION_DATE'
]


# Load supported categories
BASE_DIR = Path(__file__).resolve().parent

with open(
    BASE_DIR / 'artifacts' / 'supported_categories.json',
    encoding='utf-8'
) as file:
    supported_categories = json.load(file)


# Fields that allow custom categories
other_fields = {
    'STRUCTURE_TYPE',
    'WORK',
    'CURRENT_USE',
    'PROPOSED_USE'
}


# Load recognized categories from the fitted encoder
def load_allowed_categories():

    allowed_categories = {
        col: set(values)
        for col, values in supported_categories.items()
    }

    model = joblib.load(
        BASE_DIR / 'artifacts' / 'permit_model.joblib'
    )

    preprocessor = model.named_steps['preprocessor']

    for name, transformer, columns in preprocessor.transformers_:

        if hasattr(transformer, 'named_steps'):

            for step in transformer.named_steps.values():

                if isinstance(step, OneHotEncoder):

                    for col, categories in zip(
                        columns, step.categories_
                    ):

                        if col in other_fields:
                            allowed_categories[col].update(
                                str(value) for value in categories
                                if str(value).strip().lower() not in [
                                    '', 'missing', 'unknown',
                                    'not known', 'nan', 'none'
                                ]
                            )

    return allowed_categories


allowed_categories = load_allowed_categories()


# Health endpoint
@app.route('/health', methods=['GET'])
def health():

    return jsonify({
        'status': 'healthy',
        'model': 'XGBoost'
    })


# Prediction endpoint
@app.route('/predict', methods=['POST'])
def predict():

    logger.info("Prediction request received")

    permit_data = request.get_json(silent=True)

    # Validate JSON
    if not isinstance(permit_data, dict):
        return jsonify({
            'error': 'Invalid JSON data'
        }), 400

    # Check missing columns
    missing_columns = [
        col for col in input_columns
        if col not in permit_data
    ]

    if missing_columns:

        logger.warning("Prediction rejected: missing input columns")

        return jsonify({
            'error': 'Missing input columns',
            'columns': missing_columns
        }), 400

    # Create DataFrame
    permit_df = pd.DataFrame([permit_data])[input_columns]

    # Validate application date
    if not isinstance(permit_data['APPLICATION_DATE'], str):
        return jsonify({
            'error': 'Invalid application date'
        }), 400

    permit_df['APPLICATION_DATE'] = pd.to_datetime(
        permit_df['APPLICATION_DATE'],
        format='%Y-%m-%d',
        errors='coerce'
    )

    if permit_df['APPLICATION_DATE'].isna().any():
        return jsonify({
            'error': 'Invalid application date'
        }), 400

    # Validate construction cost
    cost = permit_data['EST_CONST_COST']

    if cost is not None:

        try:
            if isinstance(cost, bool):
                raise ValueError

            cost = float(cost)

            if not np.isfinite(cost) or cost < 0:
                raise ValueError

        except (ValueError, TypeError, OverflowError):

            return jsonify({
                'error': 'Invalid construction cost'
            }), 400

    permit_df['EST_CONST_COST'] = np.nan if cost is None else cost

    # Validate categorical data types
    for col in allowed_categories:

        value = permit_data[col]

        if value is not None and not isinstance(value, str):
            return jsonify({
                'error': f'Invalid value for {col}'
            }), 400

        value = value.strip() if value is not None else ''

        if col in ['POSTAL', 'WARD_GRID']:
            value = value.upper()

        permit_df[col] = pd.Series(
            [value if value else np.nan],
            dtype=object
        )

    try:

        # Normalize categories using existing feature engineering
        normalized_df = engineer_features(permit_df)

        # Validate category membership
        for col, allowed_values in allowed_categories.items():

            original_value = permit_df[col].iloc[0]
            value = normalized_df[col].iloc[0]

            # Allow optional fields to remain empty
            if pd.isna(original_value):

                if col == 'PERMIT_TYPE':
                    return jsonify({
                        'error': 'Permit type is required'
                    }), 400

                continue

            # Reject unsupported categories
            if pd.isna(value) or value not in allowed_values:

                logger.warning(
                    "Prediction rejected: unsupported category in %s",
                    col
                )

                return jsonify({
                    'error': f'Unsupported value for {col}'
                }), 400

        # Generate prediction
        predictions = predict_permits(permit_df)

        logger.info("Prediction generated successfully")

        return jsonify({
            'predicted_days': float(predictions[0])
        })

    except Exception:

        logger.exception("Prediction failed unexpectedly")

        return jsonify({
            'error': 'Unable to generate prediction'
        }), 500


# Frontend
@app.route('/', methods=['GET'])
def home():

    return render_template(
        'index.html',
        categories=supported_categories,
        other_fields=other_fields
    )


# Local development server
if __name__ == '__main__':

    app.run(
        debug=True,
        use_reloader=False,
        port=5001
    )