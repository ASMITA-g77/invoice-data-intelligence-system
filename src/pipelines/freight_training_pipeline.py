
from sklearn.model_selection import train_test_split

from src.components.data_ingestion import load_freight_data
from src.components.data_transformation import prepare_freight_data
from src.components.freight_model_trainer import train_freight_models


def run_freight_training():
    # 1. Ingest
    df = load_freight_data()

    # 2. Transform
    X, y = prepare_freight_data(df)

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # 4. Train and evaluate
    best_model, best_result, all_results = train_freight_models(
        X_train, X_test, y_train, y_test
    )

    print("\n--- MODEL COMPARISON ---")
    print(all_results)

    return best_model


if __name__ == "__main__":
    run_freight_training()
