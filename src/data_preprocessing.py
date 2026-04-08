import pandas as pd

def load_data(path):
    df = pd.read_excel(path)
    return df


def clean_data(df):

    df.columns = df.columns.str.lower().str.strip()

    df['total charges'] = pd.to_numeric(df['total charges'], errors='coerce')
    df['total charges'].fillna(df['total charges'].median(), inplace=True)

    drop_cols = [
        'latitude',
        'longitude',
        'churn score',
        'cltv',
        'churn reason',
        'churn value'
    ]

    for col in drop_cols:
        if col in df.columns:
            df.drop(col, axis=1, inplace=True)

    return df


def save_clean_data(df, path):
    df.to_csv(path, index=False)


if __name__ == "__main__":

    raw_path = "data/raw/Telco_customer_churn.xlsx"
    processed_path = "data/processed/clean_customer_churn.csv"

    df = load_data(raw_path)
    df = clean_data(df)

    save_clean_data(df, processed_path)

    print("Data preprocessing completed")