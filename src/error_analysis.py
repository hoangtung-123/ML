from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

SPLIT_DIR = ROOT / "data" / "splits"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "reports" / "results"

TARGET = "income"
POSITIVE_LABEL = ">50K"
NEGATIVE_LABEL = "<=50K"


def main():
    test_path = SPLIT_DIR / "test.csv"

    df = pd.read_csv(test_path)

    X = df.drop(columns=[TARGET])

    y_true = (
        df[TARGET]
        .astype(str)
        .str.strip()
        .str.rstrip(".")
    )

    with open(
        MODEL_DIR / "best_model_config.json",
        encoding="utf-8"
    ) as f:
        config = json.load(f)

    threshold = float(config["selected_threshold"])

    model_package = joblib.load(
        MODEL_DIR / f"{config['selected_model']}.joblib"
    )

    model = model_package["pipeline"]
    features = model_package["features"]

    probabilities = model.predict_proba(
        X[features]
    )

    positive_index = list(model.classes_).index(
        POSITIVE_LABEL
    )

    y_prob = probabilities[:, positive_index]

    y_pred = np.where(
        y_prob >= threshold,
        POSITIVE_LABEL,
        NEGATIVE_LABEL
    )

    # Tạo bảng kết quả
    result = X.copy()

    result["actual_income"] = y_true.values
    result["predicted_income"] = y_pred
    result["probability_over_50K"] = y_prob

    result["error_type"] = "Correct"

    result.loc[
        (y_true.values == NEGATIVE_LABEL) &
        (y_pred == POSITIVE_LABEL),
        "error_type"
    ] = "False Positive"

    result.loc[
        (y_true.values == POSITIVE_LABEL) &
        (y_pred == NEGATIVE_LABEL),
        "error_type"
    ] = "False Negative"

    # Chỉ lấy các mẫu dự đoán sai
    errors = result[
        result["error_type"] != "Correct"
    ].copy()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    errors.to_csv(
        RESULT_DIR / "error_analysis.csv",
        index=False
    )

    # Tổng hợp lỗi
    summary = (
        result["error_type"]
        .value_counts()
        .rename_axis("error_type")
        .reset_index(name="count")
    )

    summary["percentage"] = (
        summary["count"] / len(result) * 100
    ).round(2)

    summary.to_csv(
        RESULT_DIR / "error_summary.csv",
        index=False
    )

    print("\nTỔNG SỐ MẪU TEST:", len(result))

    print("\nTHỐNG KÊ LỖI:")
    print(summary.to_string(index=False))

    print("\nSố False Positive:",
          (result["error_type"] == "False Positive").sum())

    print("Số False Negative:",
          (result["error_type"] == "False Negative").sum())

    print("\nĐã lưu:")
    print("reports/results/error_analysis.csv")
    print("reports/results/error_summary.csv")


if __name__ == "__main__":
    main()