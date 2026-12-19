from app import app
import pytest
from app import allowed_categories, supported_categories
def valid_permit():

    return {
        'PERMIT_TYPE': 'building additions/alterations',
        'STRUCTURE_TYPE': 'apartment building',
        'WORK': 'addition to existing building',
        'POSTAL': 'M1B',
        'WARD_GRID': None,
        'CURRENT_USE': 'apartment building',
        'PROPOSED_USE': 'apartment building',
        'EST_CONST_COST': 250000,
        'APPLICATION_DATE': '2026-12-18'
    }
@pytest.mark.parametrize("column", [
    'PERMIT_TYPE',
    'STRUCTURE_TYPE',
    'WORK',
    'POSTAL',
    'WARD_GRID',
    'CURRENT_USE',
    'PROPOSED_USE'
])
def test_invalid_category(column):

    client = app.test_client()

    permit = valid_permit()

    permit[column] = 'random_gibberish'

    response = client.post('/predict', json=permit)

    assert response.status_code == 400
    assert response.json['error'] == f'Unsupported value for {column}'


def test_health():
    client = app.test_client()
    response = client.get('/health')

    assert response.status_code == 200
    assert response.json['status'] == 'healthy'


def test_valid_permit():
    client = app.test_client()
    response = client.post('/predict', json=valid_permit())

    assert response.status_code == 200
    assert response.json['predicted_days'] >= 0


def test_missing_inputs():
    client = app.test_client()
    response = client.post('/predict', json={})

    assert response.status_code == 400


def test_negative_cost():
    client = app.test_client()

    permit = valid_permit()
    permit['EST_CONST_COST'] = -5000

    response = client.post('/predict', json=permit)

    assert response.status_code == 400
    assert response.json['error'] == 'Invalid construction cost'


def test_invalid_date():
    client = app.test_client()

    permit = valid_permit()
    permit['APPLICATION_DATE'] = 'invalid-date'

    response = client.post('/predict', json=permit)

    assert response.status_code == 400
    
def test_other_recognized_category():

    client = app.test_client()

    permit = valid_permit()

    rare_work = (
        allowed_categories['WORK']
        - set(supported_categories['WORK'])
    )

    permit['WORK'] = sorted(rare_work)[0]

    response = client.post('/predict', json=permit)

    assert response.status_code == 200
    assert response.json['predicted_days'] >= 0