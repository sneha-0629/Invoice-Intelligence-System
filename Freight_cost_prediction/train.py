import joblib

from data_preprocessing import (
    load_invoice_data,
    prepare_features,
    split_data,
    scale_features
)

from modeling import (
    train_linear_regression,
    train_decision_tree,
    train_random_forest,
    evaluate_model
)


def main():

    df = load_invoice_data()

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    X_train_scaled, X_test_scaled = scale_features(
        X_train,
        X_test
    )

    lr = train_linear_regression(X_train_scaled, y_train)
    dt = train_decision_tree(X_train_scaled, y_train)
    rf = train_random_forest(X_train_scaled, y_train)

    results = []

    results.append(("Linear Regression", lr,
                    evaluate_model(lr, X_test_scaled, y_test, "Linear Regression")))

    results.append(("Decision Tree", dt,
                    evaluate_model(dt, X_test_scaled, y_test, "Decision Tree")))

    results.append(("Random Forest", rf,
                    evaluate_model(rf, X_test_scaled, y_test, "Random Forest")))

    best_model = min(results, key=lambda x: x[2])

    joblib.dump(best_model[1], "../models/freight_model.pkl")

    print("\nBest Model:", best_model[0])


if __name__ == "__main__":
    main()