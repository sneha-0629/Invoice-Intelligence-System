import joblib

from data_preprocessing import (
    load_invoice_data,
    apply_labels,
    split_data,
    scale_features
)

from modelling_evaluation import (
    train_random_forest,
    evaluate_classifier
)


FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars"
]

TARGET = "flag_invoice"


def main():

    df = load_invoice_data()

    df = apply_labels(df)

    X_train, X_test, y_train, y_test = split_data(
        df,
        FEATURES,
        TARGET
    )

    X_train_scaled, X_test_scaled = scale_features(
        X_train,
        X_test
    )

    model = train_random_forest(
        X_train_scaled,
        y_train
    )

    evaluate_classifier(
        model,
        X_test_scaled,
        y_test
    )

    joblib.dump(
        model,
        "../models/invoice_flag_model.pkl"
    )

    print("\nInvoice flag model saved")


if __name__ == "__main__":
    main()