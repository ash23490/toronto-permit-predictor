import pandas as pd
import numpy as np
from features import engineer_features

def sample_permit():
    return pd.DataFrame({
        'PERMIT_TYPE': ['  NEW HOUSES  '],
        'STRUCTURE_TYPE': ['single family dwelling'],
        'WORK': ['new building'],
        'POSTAL': ['M5V'],
        'WARD_GRID': [None],
        'CURRENT_USE': ['residential'],
        'PROPOSED_USE': ['residential'],
        'EST_CONST_COST': [250000.0],
        'APPLICATION_DATE': [pd.Timestamp('2026-12-15')]
    })
def test_date_extraction():
    sample_data = sample_permit()
    sample_data = sample_permit()
    engineered_data = engineer_features(sample_data)
    assert engineered_data.loc[0, 'APPLICATION_YEAR'] == 2026 
    assert engineered_data.loc[0, 'APPLICATION_MONTH'] == 12
    assert engineered_data.loc[0, 'APPLICATION_QUARTER'] == 4
    

def test_text_normalization():
    engineered_data = engineer_features(sample_permit())

    assert engineered_data.loc[0, 'PERMIT_TYPE'] == 'new houses'


def test_no_use_change():
    engineered_data = engineer_features(sample_permit())

    assert engineered_data.loc[0, 'USE_CHANGED'] == 0


def test_use_change():
    sample_data = sample_permit()
    sample_data.loc[0, 'PROPOSED_USE'] = 'commercial'

    engineered_data = engineer_features(sample_data)

    assert engineered_data.loc[0, 'USE_CHANGED'] == 1


def test_missing_ward():
    engineered_data = engineer_features(sample_permit())

    assert pd.isna(engineered_data.loc[0, 'WARD_GRID'])


def test_negative_cost():
    sample_data = sample_permit()
    sample_data.loc[0, 'EST_CONST_COST'] = -5000

    engineered_data = engineer_features(sample_data)

    assert pd.isna(engineered_data.loc[0, 'EST_CONST_COST'])
    assert pd.isna(engineered_data.loc[0, 'LOG_CONST_COST'])   
    
     