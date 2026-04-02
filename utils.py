import pandas as pd
from imblearn.over_sampling import SMOTE

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess_data(df):
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    smote = SMOTE()
    X_res, y_res = smote.fit_resample(X, y)

    return X_res, y_res