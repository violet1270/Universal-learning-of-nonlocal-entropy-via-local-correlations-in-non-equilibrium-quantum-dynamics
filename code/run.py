import argparse
import os
import pickle
import joblib

from model import (
    EnhancedMLP,
    load_and_preprocess_data,
    evaluate_model
)


def main(args):
    # -------------------------
    # 1. Path checks
    # -------------------------
    model_path = os.path.join(args.model_dir, "model.pkl")
    scaler_path = os.path.join(args.model_dir, "scaler.save")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"model.pkl not found: {model_path}")

    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"scaler.save not found: {scaler_path}")

    if not os.path.exists(args.test_data):
        raise FileNotFoundError(f"Test data not found: {args.test_data}")

    # -------------------------
    # 2. Load scaler_info (using joblib)
    # -------------------------
    scaler_info = joblib.load(scaler_path)

    # -------------------------
    # 3. Load and preprocess test data
    # -------------------------
    test_features, test_targets, _ = load_and_preprocess_data(
        file_path=args.test_data,
        scaler_info=scaler_info,
        is_train=False
    )

    # -------------------------
    # 4. Load trained model
    # -------------------------
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    model.eval()

    # -------------------------
    # 5. Evaluate model
    # -------------------------
    evaluate_model(
        model=model,
        features=test_features,
        targets=test_targets,
        eval_file_path=args.test_data
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Reproduce evaluation results for nonlocal entropy prediction"
    )

    parser.add_argument(
        "--model_dir",
        type=str,
        required=True,
        help="Directory containing model.pkl and scaler.save"
    )

    parser.add_argument(
        "--test_data",
        type=str,
        required=True,
        help="CSV file used for evaluation"
    )

    args = parser.parse_args()
    main(args)
