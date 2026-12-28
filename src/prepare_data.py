from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split


# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = ROOT / "data" / "raw" / "adult_full.csv"
SPLIT_DIR = ROOT / "data" / "splits"
RESULT_DIR = ROOT / "reports" / "results"
FIGURE_DIR = ROOT / "reports" / "figures"

RANDOM_STATE = 42
TARGET_CANDIDATES = ["income", "class", "target", "income_class"]


# ==========================================
# 2. ĐỌC VÀ CHUẨN HÓA DỮ LIỆU
# ==========================================

def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu: {DATA_FILE}\n"
            "Hãy chạy Giai đoạn 2 trước."
        )

    df = pd.read_csv(DATA_FILE)

    # Chuẩn hóa tên cột
    df.columns = df.columns.astype(str).str.strip()

    # Tìm cột nhãn
    target_col = None

    for col in df.columns:
        if col.lower() in TARGET_CANDIDATES:
            target_col = col
            break

    if target_col is None:
        raise ValueError(
            "Không tìm thấy cột nhãn income/class/target. "
            f"Các cột hiện có: {df.columns.tolist()}"
        )

    # Chuẩn hóa chuỗi và ký hiệu thiếu
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace({
            "?": pd.NA,
            "": pd.NA
        })

    # Chuẩn hóa nhãn Adult
    df[target_col] = (
        df[target_col]
        .astype("string")
        .str.strip()
        .str.rstrip(".")
    )

    return df, target_col


# ==========================================
# 3. CHIA TRAIN / VALIDATION / TEST
# ==========================================

def split_data(df, target_col):
    # Loại các dòng không có nhãn vì không thể dùng
    # trong bài toán học có giám sát.
    df = df.dropna(subset=[target_col]).copy()

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Chia 70% Train và 30% phần còn lại
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Chia phần còn lại thành Validation và Test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    )


# ==========================================
# 4. LƯU CÁC TẬP DỮ LIỆU
# ==========================================

def save_splits(X_train, X_val, X_test,
                y_train, y_val, y_test):

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    datasets = {
        "train": (X_train, y_train),
        "validation": (X_val, y_val),
        "test": (X_test, y_test)
    }

    for name, (X, y) in datasets.items():
        output = X.copy()
        output["income"] = y

        output.to_csv(
            SPLIT_DIR / f"{name}.csv",
            index=False
        )

    summary = []

    for name, (_, y) in datasets.items():
        counts = y.value_counts()

        for label, count in counts.items():
            summary.append({
                "dataset": name,
                "income": label,
                "count": int(count),
                "percentage": round(
                    count / len(y) * 100, 2
                )
            })

    pd.DataFrame(summary).to_csv(
        SPLIT_DIR / "split_summary.csv",
        index=False
    )

    print("\nĐã lưu Train, Validation và Test.")
    print("Train:", len(X_train))
    print("Validation:", len(X_val))
    print("Test:", len(X_test))


# ==========================================
# 5. EDA TRÊN TẬP TRAIN
# ==========================================

def analyze_train(X_train, y_train):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    train = X_train.copy()
    train["income"] = y_train

    report = []

    report.append("PROJECT 14 - TRAIN DATA EDA")
    report.append("=" * 50)
    report.append(f"So dong: {len(train)}")
    report.append(f"So cot: {train.shape[1]}")
    report.append("")

    report.append("1. KIEU DU LIEU")
    report.append(str(train.dtypes))
    report.append("")

    report.append("2. GIA TRI THIEU")
    report.append(str(train.isna().sum()))
    report.append("")

    report.append("3. SO DONG TRUNG LAP")
    report.append(str(train.duplicated().sum()))
    report.append("")

    report.append("4. PHAN BO NHAN")
    report.append(str(train["income"].value_counts()))
    report.append("")
    report.append(
        str(
            (train["income"].value_counts(normalize=True) * 100)
            .round(2)
        )
    )

    # Kiểm tra ngoại lệ bằng IQR, không tự động xóa
    numeric_cols = X_train.select_dtypes(
        include="number"
    ).columns

    outlier_rows = []

    for col in numeric_cols:
        q1 = X_train[col].quantile(0.25)
        q3 = X_train[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = (
            (X_train[col] < lower) |
            (X_train[col] > upper)
        ).sum()

        outlier_rows.append({
            "feature": col,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": int(count)
        })

    outlier_df = pd.DataFrame(outlier_rows)

    outlier_df.to_csv(
        RESULT_DIR / "train_iqr_outliers.csv",
        index=False
    )

    report.append("")
    report.append("5. NGOAI LE THEO IQR")
    report.append(str(outlier_df))

    with open(
        RESULT_DIR / "train_eda_report.txt",
        "w",
        encoding="utf-8"
    ) as f:
        f.write("\n".join(report))

    # Biểu đồ phân bố nhãn
    plt.figure(figsize=(7, 5))
    sns.countplot(
        data=train,
        x="income",
        order=train["income"].value_counts().index
    )
    plt.title("Phan bo nhan thu nhap - Train")
    plt.xlabel("Income")
    plt.ylabel("So luong")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "train_income_distribution.png",
        dpi=150
    )
    plt.close()

    # Histogram các biến số
    for col in numeric_cols:
        plt.figure(figsize=(7, 4))
        sns.histplot(
            data=X_train,
            x=col,
            kde=True
        )
        plt.title(f"Phan bo {col}")
        plt.tight_layout()
        plt.savefig(
            FIGURE_DIR / f"train_{col}_distribution.png",
            dpi=150
        )
        plt.close()

    print("\nĐã hoàn thành EDA trên tập Train.")


# ==========================================
# 6. CHẠY CHƯƠNG TRÌNH
# ==========================================

def main():
    df, target_col = load_data()

    print("Kích thước dữ liệu:", df.shape)
    print("Cột nhãn:", target_col)

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_data(df, target_col)

    save_splits(
        X_train, X_val, X_test,
        y_train, y_val, y_test
    )

    analyze_train(X_train, y_train)

    print("\nHOAN THANH GIAI DOAN 3!")


if __name__ == "__main__":
    main()