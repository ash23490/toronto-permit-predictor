import numpy as np
import pandas as pd
from predictor import predict_permits


def test_valid_prediction():
    permit = pd.DataFrame({
        'PERMIT_TYPE': ['new houses'],
        'STRUCTURE_TYPE': ['single family dwelling'],
        'WORK': ['new building'],
        'POSTAL': ['M5V'],
        'WARD_GRID': [None],
        'CURRENT_USE': ['vacant'],
        'PROPOSED_USE': ['single family dwelling'],
        'EST_CONST_COST': [250000.0],
        'APPLICATION_DATE': [pd.Timestamp('2026-12-15')]
    })

    predictions = predict_permits(permit)

    assert len(predictions) == 1
    assert np.isfinite(predictions[0])
    assert predictions[0] >= 0