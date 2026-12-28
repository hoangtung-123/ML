from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from src.preprocessing import build_preprocessor


# ==========================================
# 1. CẤU HÌNH
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

SPLIT_DIR = ROOT / "data" / "splits"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "reports" / "results"

TARGET = "income"
POSITIVE_LABEL = ">50K"

C_VALUES = [0.01, 0.1, 1, 10, 100]
SENSITIVE_COLUMNS = ["sex", "race"]

RANDOM_STATE = 42


# ==========================================
# 2. ĐỌC DỮ LIỆU
# ==========================================

def load_split(name):
    path = SPLIT_DIR / f"{name}.csv"

    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy {path}")

    df = pd.read_csv(path)

    if TARGET not in df.columns:
        raise ValueError(
            f"Không tìm thấy cột {TARGET} trong {path}"
        )

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(str).str.strip().str.rstrip(".")

    return X, y


# ==========================================
# 3. TÍNH CÁC CHỈ SỐ ĐÁNH GIÁ
# ==========================================

def calculate_metrics(y_true, y_pred, y_prob):
    y_binary = (y_true == POSITIVE_LABEL).astype(int)

    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true,
            y_pred,
            pos_label=POSITIVE_LABEL,
            zero_division=0
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            pos_label=POSITIVE_LABEL,
            zero_division=0
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            pos_label=POSITIVE_LABEL,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(y_binary, y_prob),
        "pr_auc": average_precision_score(y_binary, y_prob)
    }

    return result


# ==========================================
# 4. XÂY DỰNG PIPELINE
# ==========================================

def build_model(X_train, C):
    preprocessor = build_preprocessor(X_train)

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                alpha=1 / C,
                max_iter=2000,
                solver="lbfgs",
                random_state=RANDOM_STATE
            )
        )
    ])

    return model


# ==========================================
# 5. HUẤN LUYỆN VÀ CHỌN C TRÊN VALIDATION
# ==========================================

def train_logistic(X_train, y_train, X_val, y_val,
                   model_name, use_sensitive):

    if use_sensitive:
        feature_columns = X_train.columns.tolist()
    else:
        feature_columns = [
            col for col in X_train.columns
            if col.lower() not in SENSITIVE_COLUMNS
        ]

    X_train_model = X_train[feature_columns].copy()
    X_val_model = X_val[feature_columns].copy()

    results = []
    best_model = None
    best_result = None

    for C in C_VALUES:
        model = build_model(X_train_model, C)

        # Chỉ fit trên Train
        model.fit(X_train_model, y_train)

        # Validation chỉ dùng để đánh giá/chọn C
        probabilities = model.predict_proba(X_val_model)

        positive_index = list(model.classes_).index(
            POSITIVE_LABEL
        )

        y_prob = probabilities[:, positive_index]

        y_pred = model.predict(X_val_model)

        metrics = calculate_metrics(
            y_val,
            y_pred,
            y_prob
        )

        row = {
            "model": model_name,
            "C": C,
            **metrics
        }

        results.append(row)

        print(
            f"{model_name} | C={C} | "
            f"PR-AUC={metrics['pr_auc']:.4f} | "
            f"F1={metrics['f1']:.4f}"
        )

        if (
            best_result is None
            or metrics["pr_auc"] > best_result["pr_auc"]
        ):
            best_result = row
            best_model = model

    # Lưu mô hình tốt nhất của cấu hình
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "pipeline": best_model,
            "features": feature_columns,
            "C": best_result["C"],
            "model_name": model_name
        },
        MODEL_DIR / f"{model_name}.joblib"
    )

    return results, best_result


# ==========================================
# 6. BASELINE
# ==========================================

def evaluate_baseline(X_train, y_train, X_val, y_val):
    baseline = DummyClassifier(
        strategy="most_frequent"
    )

    baseline.fit(X_train, y_train)

    y_pred = baseline.predict(X_val)

    probabilities = baseline.predict_proba(X_val)
    positive_index = list(baseline.classes_).index(
        POSITIVE_LABEL
    )
    y_prob = probabilities[:, positive_index]

    metrics = calculate_metrics(
        y_val,
        y_pred,
        y_prob
    )

    return {
        "model": "baseline",
        "C": None,
        **metrics
    }


# ==========================================
# 7. CHƯƠNG TRÌNH CHÍNH
# ==========================================

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("validation")

    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)

    if POSITIVE_LABEL not in set(y_train):
        raise ValueError(
            f"Không tìm thấy nhãn {POSITIVE_LABEL}. "
            f"Nhãn hiện có: {sorted(y_train.unique())}"
        )

    # Baseline
    baseline_result = evaluate_baseline(
        X_train, y_train, X_val, y_val
    )

    print("\nBASELINE")
    print(baseline_result)

    all_results = [baseline_result]
    best_results = []

    # Logistic không dùng sex/race
    results_a, best_a = train_logistic(
        X_train,
        y_train,
        X_val,
        y_val,
        model_name="logistic_without_sensitive",
        use_sensitive=False
    )

    # Logistic dùng toàn bộ đặc trưng
    results_b, best_b = train_logistic(
        X_train,
        y_train,
        X_val,
        y_val,
        model_name="logistic_with_sensitive",
        use_sensitive=True
    )

    all_results.extend(results_a)
    all_results.extend(results_b)

    best_results.extend([best_a, best_b])

    # Lưu kết quả
    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        RESULT_DIR / "validation_model_comparison.csv",
        index=False
    )

    best_df = pd.DataFrame(best_results)

    best_df.to_csv(
        RESULT_DIR / "validation_best_models.csv",
        index=False
    )

    # Chọn mô hình tổng thể theo PR-AUC Validation
    overall_best = max(
        best_results,
        key=lambda row: row["pr_auc"]
    )

    config = {
        "selected_model": overall_best["model"],
        "selected_C": float(overall_best["C"]),
        "selection_metric": "validation_pr_auc",
        "validation_pr_auc": float(overall_best["pr_auc"]),
        "random_state": RANDOM_STATE,
        "positive_label": POSITIVE_LABEL
    }

    with open(
        MODEL_DIR / "best_model_config.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    print("\nMÔ HÌNH TỐT NHẤT TRÊN VALIDATION")
    print(config)

    print("\nĐã lưu kết quả tại reports/results/")
    print("Đã lưu Pipeline tại models/")


if __name__ == "__main__":
    main()