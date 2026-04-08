import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier


def load_data(path):
    return pd.read_csv(path)


def prepare_features(df, encoders=None, fit_encoders=False):

    X = df.drop('churn label', axis=1)
    y = df['churn label'].map({'Yes':1, 'No':0})

    drop_cols = ['count', 'zip code']

    for col in drop_cols:
        if col in X.columns:
            X = X.drop(col, axis=1)

    if fit_encoders or encoders is None:
        encoders = {}
        for col in X.select_dtypes(include='object').columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            encoders[col] = le
    else:
        for col in X.select_dtypes(include='object').columns:
            if col in encoders:
                X[col] = encoders[col].transform(X[col])

    return X, y, encoders


def train_model(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model, scaler


if __name__ == "__main__":

    df = load_data("data/processed/clean_customer_churn.csv")

    X, y, encoders = prepare_features(df, fit_encoders=True)

    model, scaler = train_model(X, y)

    joblib.dump(model, "models/churn_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(encoders, "models/encoders.pkl")
    joblib.dump(list(X.columns), "models/feature_columns.pkl")

    print("Model training completed")