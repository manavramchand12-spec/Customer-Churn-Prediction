import pandas as pd
import joblib

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# import the same preprocessing used in training
from train_model import prepare_features


def evaluate(model, X, y):

    predictions = model.predict(X)

    print("Accuracy:", accuracy_score(y, predictions))
    print("\nConfusion Matrix:\n", confusion_matrix(y, predictions))
    print("\nClassification Report:\n", classification_report(y, predictions))


if __name__ == "__main__":

    model = joblib.load("models/churn_model.pkl")

    df = pd.read_csv("data/processed/clean_customer_churn.csv")

    # use the SAME preprocessing as training
    X, y = prepare_features(df)

    evaluate(model, X, y)