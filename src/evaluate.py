from pathlib import Path
import json

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    brier_score_loss
)
from sklearn.calibration import calibration_curve


ROOT = Path(__file__).resolve().parent.parent

SPLIT_DIR = ROOT / "data" / "splits"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "reports" / "results"
FIGURE_DIR = ROOT / "reports" / "figures"

TARGET = "income"
POSITIVE_LABEL = ">50K"

THRESHOLDS = [0.35, 0.50, 0.65]


def load_split(name):
    df = pd.read_csv(SPLIT_DIR / f"{name}.csv")

    X = df.drop(columns=[TARGET])
    y = (
        df[TARGET]
        .astype(str)
        .str.strip()
        .str.rstrip(".")
    )

    return X, y


def get_probabilities(model_package, X):
    model = model_package["pipeline"]
    features = model_package["features"]

    X_selected = X[features].copy()

    probabilities = model.predict_proba(X_selected)

    positive_index = list(model.classes_).index(
        POSITIVE_LABEL
    )

    return probabilities[:, positive_index]


def calculate_metrics(y_true, y_prob, threshold):
    y_binary = (y_true == POSITIVE_LABEL).astype(int)

    y_pred = [
        POSITIVE_LABEL if p >= threshold else "<=50K"
        for p in y_prob
    ]

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred,
            pos_label=POSITIVE_LABEL,
            zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred,
            pos_label=POSITIVE_LABEL,
            zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred,
            pos_label=POSITIVE_LABEL,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(y_binary, y_prob),
        "pr_auc": average_precision_score(y_binary, y_prob),
        "brier_score": brier_score_loss(y_binary, y_prob)
    }


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # Đọc cấu hình được chọn từ Validation
    with open(
        MODEL_DIR / "best_model_config.json",
        encoding="utf-8"
    ) as f:
        config = json.load(f)

    model_name = config["selected_model"]

    model_package = joblib.load(
        MODEL_DIR / f"{model_name}.joblib"
    )

    # =====================================
    # 1. ĐÁNH GIÁ NGƯỠNG TRÊN VALIDATION
    # =====================================

    X_val, y_val = load_split("validation")

    val_prob = get_probabilities(
        model_package,
        X_val
    )

    threshold_results = []

    for threshold in THRESHOLDS:
        result = calculate_metrics(
            y_val,
            val_prob,
            threshold
        )

        threshold_results.append(result)

    threshold_df = pd.DataFrame(threshold_results)

    threshold_df.to_csv(
        RESULT_DIR / "validation_threshold_comparison.csv",
        index=False
    )

    # Chọn ngưỡng có F1 cao nhất trên Validation
    best_threshold_row = threshold_df.loc[
        threshold_df["f1"].idxmax()
    ]

    selected_threshold = float(
        best_threshold_row["threshold"]
    )

    config["selected_threshold"] = selected_threshold

    with open(
        MODEL_DIR / "best_model_config.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    print("\nSO SÁNH NGƯỠNG TRÊN VALIDATION")
    print(threshold_df.to_string(index=False))

    print("\nNgưỡng được chọn:", selected_threshold)

    # =====================================
    # 2. CALIBRATION CURVE TRÊN VALIDATION
    # =====================================

    y_val_binary = (y_val == POSITIVE_LABEL).astype(int)

    fraction_positive, mean_predicted = calibration_curve(
        y_val_binary,
        val_prob,
        n_bins=10,
        strategy="quantile"
    )

    plt.figure(figsize=(7, 6))

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        label="Logistic Regression"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title("Calibration Curve - Validation")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "validation_calibration_curve.png",
        dpi=150
    )

    plt.close()

    # =====================================
    # 3. ĐÁNH GIÁ CUỐI CÙNG TRÊN TEST
    # =====================================

    X_test, y_test = load_split("test")

    test_prob = get_probabilities(
        model_package,
        X_test
    )

    test_result = calculate_metrics(
        y_test,
        test_prob,
        selected_threshold
    )

    test_result["model"] = model_name
    test_result["C"] = config["selected_C"]

    test_df = pd.DataFrame([test_result])

    test_df.to_csv(
        RESULT_DIR / "final_test_metrics.csv",
        index=False
    )

    y_test_pred = [
        POSITIVE_LABEL if p >= selected_threshold else "<=50K"
        for p in test_prob
    ]

    cm = confusion_matrix(
        y_test,
        y_test_pred,
        labels=["<=50K", ">50K"]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["<=50K", ">50K"]
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title("Confusion Matrix - Test")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "final_test_confusion_matrix.png",
        dpi=150
    )

    plt.close()

    print("\nKẾT QUẢ CUỐI CÙNG TRÊN TEST")
    print(test_df.to_string(index=False))

    print("\nĐã lưu kết quả đánh giá tại reports/results/")
    print("Đã lưu biểu đồ tại reports/figures/")


if __name__ == "__main__":
    main()  