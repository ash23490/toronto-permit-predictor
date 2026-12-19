import numpy as np
def engineer_features(df):
    df = df.copy()

    # 6.1 Date feature extraction
    df['APPLICATION_YEAR'] = df['APPLICATION_DATE'].dt.year
    df['APPLICATION_MONTH'] = df['APPLICATION_DATE'].dt.month
    df['APPLICATION_QUARTER'] = df['APPLICATION_DATE'].dt.quarter
    df['APPLICATION_DAYOFWEEK'] = df['APPLICATION_DATE'].dt.dayofweek

    df = df.drop(columns='APPLICATION_DATE')

    # 6.2 Categorical standardization
    cols = [
        'CURRENT_USE', 'PROPOSED_USE',
        'STRUCTURE_TYPE', 'WORK', 'PERMIT_TYPE'
    ]

    for col in cols:
        df[col] = df[col].str.lower().str.strip()

    cols = ['CURRENT_USE', 'PROPOSED_USE']

    for col in cols:
        df[col] = df[col].str.replace('-', ' ', regex=False)
        df[col] = df[col].str.replace(r'\s+', ' ', regex=True)
        df[col] = df[col].str.strip()

    # Dictionary mapping
    replaced_dictionary_index = {
        'sfd': 'single family dwelling',
        'single family': 'single family dwelling',
        'detached sfd': 'sfd detached',
        'sfd det': 'sfd detached',
        'single family detached': 'sfd detached',
        'apt': 'apartment',
        'stacked townhouses': 'stacked townhouse'
    }

    for col in cols:
        df[col] = df[col].replace(replaced_dictionary_index)

    # 6.3 Geographical feature engineering
    df['POSTAL'] = df['POSTAL'].str.strip().replace('', np.nan).str.upper()

    df['WARD_GRID'] = df['WARD_GRID'].astype('string').astype(object)

    df['WARD_GRID'] = df['WARD_GRID'].where(
    df['WARD_GRID'].notna(), np.nan
)

    # 6.4 Construction feature engineering
    # df['NET_DWELLING_UNITS'] = (df['DWELLING_UNITS_CREATED'] - df['DWELLING_UNITS_LOST']) 
    # i do not need this line as i tested model a without this features gives bettter predictions 

    df.loc[df['EST_CONST_COST'] < 0, 'EST_CONST_COST'] = np.nan

    df['LOG_CONST_COST'] = np.log1p(df['EST_CONST_COST'])

    # Building usage change
    df['USE_CHANGED'] = np.nan

    current_known = (
        df['CURRENT_USE'].notna() &
        ~df['CURRENT_USE'].isin(['unknown', 'not known', ''])
    )

    proposed_known = (
        df['PROPOSED_USE'].notna() &
        ~df['PROPOSED_USE'].isin(['unknown', 'not known', ''])
    )

    both_known = current_known & proposed_known

    df.loc[
        both_known & (df['CURRENT_USE'] == df['PROPOSED_USE']),
        'USE_CHANGED'
    ] = 0

    df.loc[
        both_known & (df['CURRENT_USE'] != df['PROPOSED_USE']),
        'USE_CHANGED'
    ] = 1

    df.loc[df['PROPOSED_USE'] == 'same', 'USE_CHANGED'] = 0

    return df
model_a_features = [
    'PERMIT_TYPE',
    'STRUCTURE_TYPE',
    'WORK',
    'POSTAL',
    'WARD_GRID',
    'CURRENT_USE',
    'PROPOSED_USE',
    'EST_CONST_COST',
    'LOG_CONST_COST',
    'USE_CHANGED',
    'APPLICATION_YEAR',
    'APPLICATION_MONTH',
    'APPLICATION_QUARTER',
    'APPLICATION_DAYOFWEEK'
]