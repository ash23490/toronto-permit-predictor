# Toronto Building Permit Processing Time Predictor

An end-to-end machine learning and MLOps portfolio project designed
to estimate building permit processing times in Toronto, Ontario,
Canada, using historical permit data.

The project covers the complete machine learning lifecycle, from
raw data exploration and preprocessing to model development,
evaluation, API development, frontend integration, automated
testing, containerization and continuous integration.

## Project Overview

Building permit processing times vary significantly depending on
permit type, construction complexity, property characteristics,
location and administrative factors.

This project investigates whether historical building permit
records can be used to estimate the number of days between
application submission and permit issuance.

The objective is to provide an independent, data-driven estimate
while demonstrating practical machine learning engineering skills.

## Project Highlights

- Analyzed 466,337 historical building permit records.
- Investigated duplicate records, missing values and inconsistent
  categorical data.
- Engineered additional numerical, categorical and temporal features.
- Implemented chronological train-validation-test splitting.
- Prevented data leakage through issuance-date restrictions and
  overlapping permit checks.
- Compared six regression algorithms.
- Evaluated two different feature sets.
- Implemented chronological cross-validation and hyperparameter tuning.
- Conducted residual analysis and permutation feature importance.
- Serialized a complete ML preprocessing and prediction pipeline.
- Developed a Flask REST API and interactive web application.
- Implemented backend domain validation.
- Passed 20 automated tests locally and inside Docker.
- Configured continuous integration using GitHub Actions.

## Dataset

The project uses historical Toronto building permit records.

**Dataset source:** [Insert original dataset URL here]

### Dataset Statistics

| Stage | Records |
|---|---:|
| Original dataset | 466,337 |
| Cleaned dataset with valid processing times | 430,600 |
| Original permit revisions retained | 388,541 |
| Final training dataset | 316,701 |
| Final testing dataset | 42,940 |

The raw dataset contains information about permit applications,
property characteristics, construction costs, geographical
attributes and permit issuance.

The raw CSV is excluded from version control to reduce repository
size and avoid unnecessary redistribution of source records.

## Machine Learning Problem

This project is a supervised regression problem.

### Target Variable

PROCESSING_DAYS represents the number of days between a permit's
application date and issuance date.

```python
PROCESSING_DAYS = ISSUED_DATE - APPLICATION_DATE
```

The objective is to predict a continuous numerical value
representing the estimated permit processing duration in days.

## Project Methodology

### 1. Data Exploration and Quality Assessment

Initial exploratory analysis investigated:

- Dataset dimensions and data types.
- Missing-value percentages.
- Duplicate permit records.
- Unique categorical values.
- Numerical feature distributions.
- Abnormal and extreme observations.

Several data quality challenges were identified, including:

- Multiple records associated with the same permit number.
- Inconsistent descriptions of building use.
- Construction costs stored as strings.
- Non-numerical placeholder values.
- Missing construction and dwelling-unit information.
- Highly skewed permit processing durations.

### 2. Data Cleaning

The dataset was cleaned using pandas and NumPy.

Cleaning operations included:

- Removing unnecessary identifier and builder-name columns.
- Removing completely duplicated records.
- Parsing application and issuance dates.
- Removing records with invalid or missing target dates.
- Cleaning construction cost values using regular expressions.
- Converting invalid construction costs to missing values.
- Removing 27 records with negative processing durations.
- Retaining valid zero-day processing records.

A significant data quality issue was discovered in the construction
cost column, where many records contained administrative placeholder
text instead of numerical values.

These values were converted to missing values rather than
incorrectly interpreted as construction costs.

### 3. Target Variable Analysis

Processing duration was calculated using application and issuance
dates.

The cleaned target distribution showed substantial right skew.

| Statistic | Processing days |
|---|---:|
| Median | 28 |
| Mean | 81.58 |
| 90th percentile | 187 |
| 95th percentile | 373 |
| 99th percentile | 926 |
| Maximum | 9,492 |

Extreme processing durations were investigated rather than
automatically removed, since unusually long processing times may
represent legitimate historical cases.

### 4. Feature Selection and Data Leakage Prevention

A major consideration was ensuring that the model did not use
information unavailable at prediction time.

The following features were excluded from model inputs:

- Issuance date
- Completion date
- Permit status
- Unique record identifiers
- Detailed street-address fields
- Builder names
- Free-text permit descriptions

The issuance date was retained separately for target creation
and chronological data splitting.

Only original permit revisions were retained to reduce the risk
of mixing original applications with subsequent permit revisions.

Some construction and property characteristics may have been
updated after application submission. Their availability at
prediction time remains a limitation of the historical dataset.

### 5. Chronological Data Splitting

Rather than randomly splitting the dataset, this project uses
chronological splitting to better represent real-world predictions.

Final training records satisfy both conditions:

- Application date before January 1, 2023.
- Issuance date before January 1, 2023.

The final test set contains applications submitted during
2023 and 2024 with observed issuance dates.

This prevents the training process from using permit outcomes
that would not have been known at the historical cutoff.

Permit-number overlap between training and testing datasets
was also checked and removed.

The final test set was reserved for model evaluation.

### 6. Exploratory Data Analysis

EDA was performed on the training dataset to investigate:

- Distribution of processing durations.
- Median processing days by permit type.
- Processing time by structure type.
- Relationship between construction costs and processing times.
- Numerical feature correlations.
- Historical processing time trends.

Matplotlib and Seaborn were used to visualize distributions,
category-level differences and temporal patterns.

Construction costs were also examined using logarithmic scaling
because of their highly skewed distribution.

### 7. Feature Engineering

A reusable feature engineering function was developed in
`features.py`.

Engineered features include:

| Feature | Description |
|---|---|
| APPLICATION_YEAR | Application year |
| APPLICATION_MONTH | Application month |
| APPLICATION_QUARTER | Calendar quarter |
| APPLICATION_DAYOFWEEK | Day of the week |
| LOG_CONST_COST | Log-transformed construction cost |
| USE_CHANGED | Whether current and proposed building uses differ |
| NET_DWELLING_UNITS | Created units minus lost units |

Additional transformations include:

- Standardizing categorical text.
- Removing unnecessary whitespace.
- Normalizing inconsistent building-use descriptions.
- Standardizing postal code capitalization.
- Treating negative construction costs as missing.
- Handling unknown or unspecified building-use values.

The same feature engineering logic is reused during inference
to reduce training-serving inconsistencies.

### 8. Feature Set Comparison

Two feature sets were evaluated.

#### Model A — 14 features

- Permit type
- Structure type
- Type of work
- Postal code
- Ward grid
- Current use
- Proposed use
- Estimated construction cost
- Log-transformed construction cost
- Building-use change
- Application year
- Application month
- Application quarter
- Application day of week

#### Model B — 25 features

Model B extends Model A with dwelling-unit information,
net dwelling units and construction area measurements.

The additional features were evaluated to determine whether
they improved generalization.

Model A ultimately achieved better validation performance,
demonstrating that adding more features does not necessarily
improve predictive accuracy.

### 9. Machine Learning Preprocessing Pipeline

Scikit-learn pipelines were used to automate preprocessing
and maintain consistent transformations.

#### Numerical pipeline

- Median imputation
- Missing-value indicators
- Standard scaling

#### Categorical pipeline

- Constant-value imputation
- One-hot encoding
- Infrequent-category grouping

Categories occurring fewer than 50 times were grouped using
OneHotEncoder to control feature dimensionality.

A ColumnTransformer combined numerical and categorical
preprocessing into a unified pipeline.

The fitted preprocessing pipeline was subsequently combined
with the regression model.

All learned preprocessing transformations were fitted using
the relevant training data rather than validation or test data.

### 10. Model Training and Comparison

Six regression algorithms were evaluated:

1. Dummy Regressor
2. Linear Regression
3. Ridge Regression
4. Decision Tree Regressor
5. Random Forest Regressor
6. XGBoost Regressor

A chronological validation period was used to compare algorithms
before final evaluation.

#### Validation Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Dummy Regressor | 46.26 | 92.10 | -0.139 |
| Linear Regression | 51.75 | 88.19 | -0.045 |
| Ridge Regression | 51.71 | 88.10 | -0.043 |
| Decision Tree | 46.89 | 80.63 | 0.127 |
| Random Forest | 46.76 | 80.61 | 0.127 |
| XGBoost — Model B | 42.91 | 80.34 | 0.133 |
| XGBoost — Model A | **42.66** | **79.74** | **0.146** |

Negative predictions from applicable models were clipped to zero,
since negative processing durations are not meaningful.

XGBoost with the smaller feature set was selected based on
validation performance.

### 11. Hyperparameter Tuning

A custom chronological cross-validation strategy was implemented
using five expanding training windows.

Validation years ranged from 2016 through 2020.

For each fold:

- Training applications preceded the validation year.
- Training outcomes were known before the validation cutoff.
- Validation applications belonged to the corresponding year.
- Overlapping permit identifiers were excluded from training.

GridSearchCV evaluated eight hyperparameter combinations,
resulting in 40 cross-validation fits.

The search space included:

| Hyperparameter | Values |
|---|---|
| Learning rate | 0.05, 0.10 |
| Maximum depth | 4, 6 |
| Number of estimators | 100, 200 |

The best cross-validation configuration was:

- Learning rate: 0.10
- Maximum depth: 4
- Number of estimators: 200
- Cross-validation MAE: 50.58 days

However, the tuned configuration performed slightly worse
than the original XGBoost configuration on the separate
2021 validation set.

| Configuration | Validation MAE |
|---|---:|
| Original XGBoost | 42.66 days |
| GridSearchCV-selected XGBoost | 42.91 days |

The original configuration was therefore retained.

This decision was based on independent validation performance,
rather than automatically selecting the GridSearchCV result.

### 12. Final Model Evaluation

The selected XGBoost pipeline was retrained on the full
historical training dataset and evaluated against the reserved
2023–2024 test set.

#### Final Test Performance

| Metric | Dummy Regressor | XGBoost |
|---|---:|---:|
| MAE | 45.00 days | **44.35 days** |
| RMSE | 97.04 days | **82.26 days** |
| R² | -0.091 | **0.216** |

Compared with the dummy baseline, XGBoost achieved:

- Approximately 1.44% lower MAE.
- Approximately 15.23% lower RMSE.
- Improved explained variance as measured by R².

The RMSE improvement indicates that the model reduces larger
prediction errors more effectively than the baseline.

The modest MAE improvement and R² also demonstrate that
permit processing times remain difficult to predict using
the available features alone.

### 13. Model Explainability and Error Analysis

Residual analysis was performed to investigate how predictive
performance varied across permit categories.

Examples of category-level test MAE:

| Permit category | MAE |
|---|---:|
| Partial permit | 190.40 days |
| New building | 158.42 days |
| Conditional permit | 82.47 days |

These results indicate that the model is less reliable for
certain complex or underrepresented permit categories.

Permutation feature importance was also calculated to evaluate
the effect of individual features on predictive performance.

The most influential features were:

| Feature | Increase in MAE after permutation |
|---|---:|
| Structure type | 5.82 days |
| Type of work | 3.50 days |
| Building-use change | 3.23 days |
| Current use | 1.35 days |
| Proposed use | 1.11 days |

Feature importance represents predictive association rather than
causation.

### 14. Model Serialization and Inference

The complete fitted preprocessing and XGBoost pipeline was
serialized using Joblib.

```text
artifacts/permit_model.joblib
```

The saved pipeline is approximately 1.19 MiB.

A reusable prediction module was implemented in `predictor.py`
to:

1. Load the trained model.
2. Receive raw permit data.
3. Apply feature engineering.
4. Select the required model features.
5. Generate processing-time predictions.
6. Clip negative predictions to zero.

Serialization consistency was verified by comparing predictions
before and after loading the saved pipeline.

Model training is not required when starting the application.

## Application Development

### REST API

A Flask REST API was developed to expose the trained model.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Interactive web interface |
| GET | /health | Application health check |
| POST | /predict | Generate a prediction |

The API receives JSON input and returns an estimated processing
duration in days.

#### Example Request

```json
{
    "PERMIT_TYPE": "building additions/alterations",
    "STRUCTURE_TYPE": "apartment building",
    "WORK": "addition to existing building",
    "POSTAL": "M1B",
    "WARD_GRID": null,
    "CURRENT_USE": "apartment building",
    "PROPOSED_USE": "apartment building",
    "EST_CONST_COST": 250000,
    "APPLICATION_DATE": "2026-12-18"
}
```

### Input Validation

Server-side validation verifies:

- Valid JSON request structure.
- Presence of required input columns.
- Valid application dates.
- Non-negative and finite construction costs.
- Appropriate categorical data types.
- Membership in recognized categorical domains.

Invalid requests return HTTP 400 responses.

Unexpected inference failures are logged and return HTTP 500
responses with a user-friendly error message.

### Dynamic Frontend

The frontend was developed using HTML, CSS, JavaScript and
Jinja templating.

The interface dynamically generates dropdown options from
categories recovered from the fitted OneHotEncoder.

Common categories are displayed in dropdowns, while selected
fields provide an Other option for recognized rare categories.

The backend independently validates custom category inputs
to prevent arbitrary strings from reaching the model.

JavaScript communicates with the Flask API using the Fetch API,
handles JSON responses and displays predictions without
refreshing the webpage.

### Logging and Error Handling

Python logging was integrated to record:

- Incoming prediction requests.
- Rejected requests.
- Successful predictions.
- Unexpected application errors.

The frontend also handles non-JSON server responses gracefully.

## System Architecture

```text
                    Browser
                       |
              HTML / CSS / JavaScript
                       |
                   HTTP JSON
                       |
                 Flask REST API
                       |
              Input Validation
                       |
             Feature Engineering
                       |
         Scikit-learn ColumnTransformer
             /                     \
     Numerical Pipeline      Categorical Pipeline
             \                     /
                       |
                XGBoost Model
                       |
              Prediction Clipping
                       |
                 JSON Response
```

## Automated Testing

The project includes 20 automated tests using pytest.

### Test Coverage

- Application date feature extraction.
- Categorical text normalization.
- Building-use change detection.
- Missing ward-grid handling.
- Negative construction cost handling.
- Serialized model inference.
- Health endpoint availability.
- Valid prediction requests.
- Missing input handling.
- Invalid application dates.
- Invalid construction costs.
- Invalid values across seven categorical fields.
- Recognition of supported rare categories.

All 20 tests passed both locally on Windows and inside
the Linux Docker container.

## Docker Containerization

The application was packaged using Docker to provide a
consistent runtime environment.

The Docker image includes:

- Python 3.13.5
- Pinned Python dependencies
- Flask application
- Feature engineering module
- Serialized ML pipeline
- Frontend assets
- Automated tests
- Gunicorn WSGI server

Gunicorn uses a threaded worker configuration with four threads
and HTTP access logging.

The raw training dataset and notebook are excluded from the
Docker build context.

### Build the Docker Image

```bash
docker build -t toronto-permit-predictor:1.1 .
```

### Run the Application

```bash
docker run --rm -p 127.0.0.1:8000:8000 toronto-permit-predictor:1.1
```

Open:

http://localhost:8000/

### Run Tests Inside Docker

```bash
docker run --rm toronto-permit-predictor:1.1 python -m pytest tests/ -v
```

## Local Development

Install project dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the Flask development server:

```bash
python app.py
```

Open:

http://localhost:5001/

Run automated tests:

```bash
python -m pytest tests/ -v
```

The development notebook additionally requires JupyterLab,
Matplotlib and Seaborn, as well as the original dataset.

## Continuous Integration

A GitHub Actions workflow is configured to automate application
verification on repository pushes and pull requests.

The workflow:

1. Checks out the source code.
2. Builds the Docker image on a Linux runner.
3. Executes all automated tests inside the container.
4. Reports whether the build and tests succeeded.

Workflow location:

```text
.github/workflows/ci.yml
```

## Project Structure

```text
toronto-permit-predictor/
├── .github/
│   └── workflows/
│       └── ci.yml
├── artifacts/
│   ├── permit_model.joblib
│   └── supported_categories.json
├── static/
│   ├── style.css
│   └── script.js
├── templates/
│   └── index.html
├── tests/
│   ├── test_features.py
│   ├── test_predictor.py
│   └── test_api.py
├── app.py
├── features.py
├── predictor.py
├── ML-Exploration.ipynb
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Data processing | Pandas, NumPy, regular expressions |
| Visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn, XGBoost |
| Model serialization | Joblib |
| Backend | Flask |
| Frontend | HTML, CSS, Jinja, JavaScript |
| Testing | pytest |
| Containerization | Docker |
| Production serving | Gunicorn |
| Continuous integration | GitHub Actions |
| Version control | Git, GitHub |

## Limitations

- The historical dataset excludes pending permits without
  observed issuance dates, introducing potential selection bias.
- Some property characteristics may have been updated after
  application submission.
- The final test MAE is approximately 44 days, indicating
  substantial uncertainty in individual predictions.
- Complex and underrepresented permit categories experience
  larger prediction errors.
- Administrative workload, staffing, regulatory changes and
  application completeness are not directly represented.
- Recognized historical categories are not necessarily
  officially validated permit classifications.
- The model may require retraining as permit processing
  patterns evolve.
- The application provides point estimates rather than
  statistically calibrated prediction intervals.

## Future Improvements

- Obtain additional permit application-time data.
- Incorporate municipal workload and backlog information.
- Investigate robust regression and alternative loss functions.
- Evaluate prediction intervals and uncertainty estimation.
- Improve categorical data standardization.
- Implement model monitoring and data drift detection.
- Evaluate automated retraining strategies.
- Deploy to a cloud hosting environment.
- Expand automated browser and integration testing.

## Disclaimer

This application is an independent educational and machine
learning portfolio project.

It is not affiliated with the City of Toronto and does not
provide official permit processing timelines.

Predictions should be interpreted as approximate estimates
rather than guaranteed processing durations.

## Author

**Asher Amir**

AI Engineering | Machine Learning | Python | Cloud Computing