import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os


def load_invoice_data():

    conn = sqlite3.connect("../data/inventory.db")

    query = """
    SELECT
        vi.PONumber,
        vi.Quantity AS invoice_quantity,
        vi.Dollars AS invoice_dollars,
        vi.Freight,
        p.Quantity AS total_item_quantity,
        p.Dollars AS total_item_dollars
    FROM vendor_invoice vi
    LEFT JOIN purchases p
    ON vi.PONumber = p.PONumber
    """

    df = pd.read_sql_query(query, conn)
    conn.close()

    return df


def create_label(row):

    if abs(row["invoice_dollars"] - row["total_item_dollars"]) > 5:
        return 1
    return 0


def apply_labels(df):

    df["flag_invoice"] = df.apply(create_label, axis=1)

    return df


def split_data(df, features, target):

    X = df[features]
    y = df[target]

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )


def scale_features(X_train, X_test):

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    os.makedirs("../models", exist_ok=True)

    joblib.dump(scaler, "../models/invoice_scaler.pkl")

    return X_train_scaled, X_test_scaled