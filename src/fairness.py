from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==========================================
# 1. CẤU HÌNH
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

SPLIT_DIR = ROOT / "data" / "splits"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "reports" / "results"
FIGURE_DIR = ROOT / "reports" / "figures"

TARGET = "income"
POSITIVE_LABEL = ">50K"
NEGATIVE_LABEL = "<=50K"

GROUP_COLUMNS = ["sex", "race"]

MIN_GROUP_SIZE = 30


# ==========================================
# 2. ĐỌC DỮ LIỆU VÀ MÔ HÌNH
# ==========================================

def load_test_data():
    path = SPLIT_DIR / "test.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu: {path}"
        )

    df = pd.read_csv(path)

    required = [TARGET] + GROUP_COLUMNS

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Thiếu các cột cần thiết: {missing}"
        )

    X = df.drop(columns=[TARGET])

    y = (
        df[TARGET]
        .astype(str)
        .str.strip()
        .str.rstrip(".")
    )

    return df, X, y


def load_model():
    with open(
        MODEL_DIR / "best_model_config.json",
        encoding="utf-8"
    ) as f:
        config = json.load(f)

    model_name = config["selected_model"]
    threshold = float(config["selected_threshold"])

    model_package = joblib.load(
        MODEL_DIR / f"{model_name}.joblib"
    )

    return model_package, threshold, config


# ==========================================
# 3. DỰ ĐOÁN XÁC SUẤT
# ==========================================

def predict_data(model_package, X, threshold):
    model = model_package["pipeline"]
    features = model_package["features"]

    X_selected = X[features].copy()

    probabilities = model.predict_proba(X_selected)

    positive_index = list(model.classes_).index(
        POSITIVE_LABEL
    )

    y_prob = probabilities[:, positive_index]

    y_pred = np.where(
        y_prob >= threshold,
        POSITIVE_LABEL,
        NEGATIVE_LABEL
    )

    return y_prob, y_pred


# ==========================================
# 4. TÍNH CÁC CHỈ SỐ FAIRNESS
# ==========================================

def calculate_group_metrics(y_true, y_pred):
    y_true_binary = (
        np.asarray(y_true) == POSITIVE_LABEL
    ).astype(int)

    y_pred_binary = (
        np.asarray(y_pred) == POSITIVE_LABEL
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true_binary,
        y_pred_binary,
        labels=[0, 1]
    ).ravel()

    total = len(y_true_binary)

    tpr = tp / (tp + fn) if (tp + fn) else np.nan
    fpr = fp / (fp + tn) if (fp + tn) else np.nan

    precision = (
        precision_score(
            y_true_binary,
            y_pred_binary,
            zero_division=0
        )
    )

    recall = (
        recall_score(
            y_true_binary,
            y_pred_binary,
            zero_division=0
        )
    )

    f1 = f1_score(
        y_true_binary,
        y_pred_binary,
        zero_division=0
    )

    return {
        "samples": total,
        "actual_positive": int(tp + fn),
        "actual_negative": int(tn + fp),
        "predicted_positive": int(tp + fp),
        "accuracy": accuracy_score(
            y_true_binary,
            y_pred_binary
        ),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "TPR": tpr,
        "FPR": fpr,
        "selection_rate": (
            (tp + fp) / total if total else np.nan
        ),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn)
    }


# ==========================================
# 5. PHÂN TÍCH THEO TỪNG NHÓM
# ==========================================

def audit_one_column(df, y_true, y_pred, column):
    rows = []

    # dropna=False giúp giữ cả nhóm thiếu dữ liệu
    grouped = df.groupby(
        column,
        dropna=False,
        sort=True
    ).indices

    for group_value, positions in grouped.items():
        positions = np.asarray(positions)

        group_y_true = y_true.iloc[positions]
        group_y_pred = y_pred[positions]

        metrics = calculate_group_metrics(
            group_y_true,
            group_y_pred
        )

        metrics["group"] = (
            "Missing"
            if pd.isna(group_value)
            else str(group_value)
        )

        metrics["attribute"] = column

        metrics["small_group_warning"] = (
            len(positions) < MIN_GROUP_SIZE
        )

        rows.append(metrics)

    return pd.DataFrame(rows)


# ==========================================
# 6. PHÂN TÍCH KẾT HỢP SEX VÀ RACE
# ==========================================

def audit_intersectional(df, y_true, y_pred):
    temp = df[GROUP_COLUMNS].copy()

    temp["y_true"] = np.asarray(y_true)
    temp["y_pred"] = np.asarray(y_pred)

    rows = []

    grouped = temp.groupby(
        GROUP_COLUMNS,
        dropna=False,
        sort=True
    )

    for group_values, group_df in grouped:
        metrics = calculate_group_metrics(
            group_df["y_true"],
            group_df["y_pred"]
        )

        metrics["sex"] = (
            "Missing"
            if pd.isna(group_values[0])
            else str(group_values[0])
        )

        metrics["race"] = (
            "Missing"
            if pd.isna(group_values[1])
            else str(group_values[1])
        )

        metrics["small_group_warning"] = (
            len(group_df) < MIN_GROUP_SIZE
        )

        rows.append(metrics)

    return pd.DataFrame(rows)


# ==========================================
# 7. TẠO BIỂU ĐỒ
# ==========================================

def plot_metric(df, group_column, metric, filename):
    if df.empty:
        return

    plot_df = df.sort_values("group")

    plt.figure(figsize=(8, 5))

    plt.bar(
        plot_df["group"].astype(str),
        plot_df[metric]
    )

    plt.ylim(0, 1)
    plt.xlabel(group_column)
    plt.ylabel(metric)
    plt.title(f"{metric} by {group_column}")
    plt.xticks(rotation=20, ha="right")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=150
    )

    plt.close()


# ==========================================
# 8. BÁO CÁO TỔNG HỢP
# ==========================================

def create_report(
    overall,
    sex_df,
    race_df,
    intersection_df,
    threshold,
    model_name
):
    lines = []

    lines.append("PROJECT 14 - FAIRNESS AUDIT")
    lines.append("=" * 60)

    lines.append(f"Model: {model_name}")
    lines.append(f"Threshold: {threshold}")
    lines.append("Evaluation data: Test")
    lines.append("")

    lines.append("1. OVERALL PERFORMANCE")
    lines.append(str(overall))
    lines.append("")

    lines.append("2. FAIRNESS BY SEX")
    lines.append(sex_df.to_string(index=False))
    lines.append("")

    lines.append("3. FAIRNESS BY RACE")
    lines.append(race_df.to_string(index=False))
    lines.append("")

    lines.append("4. INTERSECTIONAL FAIRNESS")
    lines.append(intersection_df.to_string(index=False))
    lines.append("")

    lines.append("5. INTERPRETATION")
    lines.append(
        "TPR measures the proportion of actual positive "
        "samples correctly identified."
    )
    lines.append(
        "FPR measures the proportion of actual negative "
        "samples incorrectly predicted as positive."
    )
    lines.append(
        "Differences between groups are descriptive "
        "and do not establish causal relationships."
    )

    lines.append(
        "Small groups should be interpreted cautiously."
    )

    with open(
        RESULT_DIR / "fairness_report.txt",
        "w",
        encoding="utf-8"
    ) as f:
        f.write("\n".join(lines))


# ==========================================
# 9. MAIN
# ==========================================

def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df, X_test, y_test = load_test_data()

    model_package, threshold, config = load_model()

    y_prob, y_pred = predict_data(
        model_package,
        X_test,
        threshold
    )

    # Hiệu năng tổng thể
    overall = calculate_group_metrics(
        y_test,
        y_pred
    )

    # Audit theo giới tính
    sex_df = audit_one_column(
        df,
        y_test,
        y_pred,
        "sex"
    )

    # Audit theo chủng tộc
    race_df = audit_one_column(
        df,
        y_test,
        y_pred,
        "race"
    )

    # Audit kết hợp
    intersection_df = audit_intersectional(
        df,
        y_test,
        y_pred
    )

    # Lưu CSV
    sex_df.to_csv(
        RESULT_DIR / "fairness_by_sex.csv",
        index=False
    )

    race_df.to_csv(
        RESULT_DIR / "fairness_by_race.csv",
        index=False
    )

    intersection_df.to_csv(
        RESULT_DIR / "fairness_intersectional.csv",
        index=False
    )

    # Biểu đồ
    plot_metric(
        sex_df,
        "sex",
        "TPR",
        "fairness_tpr_by_sex.png"
    )

    plot_metric(
        race_df,
        "race",
        "TPR",
        "fairness_tpr_by_race.png"
    )

    plot_metric(
        sex_df,
        "sex",
        "FPR",
        "fairness_fpr_by_sex.png"
    )

    plot_metric(
        race_df,
        "race",
        "FPR",
        "fairness_fpr_by_race.png"
    )

    # Báo cáo
    create_report(
        overall,
        sex_df,
        race_df,
        intersection_df,
        threshold,
        config["selected_model"]
    )

    print("\nFAIRNESS AUDIT HOÀN THÀNH")

    print("\nHIỆU NĂNG THEO GIỚI TÍNH")
    print(
        sex_df[
            ["group", "samples", "accuracy",
             "precision", "recall", "f1",
             "TPR", "FPR"]
        ].to_string(index=False)
    )

    print("\nHIỆU NĂNG THEO CHỦNG TỘC")
    print(
        race_df[
            ["group", "samples", "accuracy",
             "precision", "recall", "f1",
             "TPR", "FPR"]
        ].to_string(index=False)
    )

    print("\nĐã lưu kết quả tại reports/results/")
    print("Đã lưu biểu đồ tại reports/figures/")


if __name__ == "__main__":
    main()