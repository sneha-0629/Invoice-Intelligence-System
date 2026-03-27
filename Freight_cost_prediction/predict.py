import joblib
import pandas as pd


def load_model():

    model = joblib.load("../models/freight_model.pkl")
    scaler = joblib.load("../models/freight_scaler.pkl")

    return model, scaler


def predict_freight(data):

    model, scaler = load_model()

    df = pd.DataFrame(data)

    df_scaled = scaler.transform(df)

    preds = model.predict(df_scaled)

    df["Predicted_Freight"] = preds

    return df


if __name__ == "__main__":

    sample = {
        "invoice_quantity":[10],
        "invoice_dollars":[1500],
        "total_item_quantity":[10],
        "total_item_dollars":[1500]
    }

    result = predict_freight(sample)

    print(result)