"""
Tải bộ dữ liệu Adult Census Income từ UCI ML Repository.
Giữ nguyên dữ liệu gốc; không làm sạch hoặc mã hóa ở giai đoạn này.
Chạy từ thư mục gốc dự án:
    python -m src.data_loader
"""
from pathlib import Path
import json
import pandas as pd
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("Dang tai Adult Census Income tu UCI...")
    adult = fetch_ucirepo(id=2)

    X = adult.data.features.copy()
    y = adult.data.targets.copy()

    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.DataFrame):
        raise TypeError("Du lieu UCI khong tra ve DataFrame nhu mong doi.")

    full = pd.concat([X, y], axis=1)

    X.to_csv(RAW_DIR / "adult_features.csv", index=False, encoding="utf-8-sig")
    y.to_csv(RAW_DIR / "adult_targets.csv", index=False, encoding="utf-8-sig")
    full.to_csv(RAW_DIR / "adult_full.csv", index=False, encoding="utf-8-sig")
    adult.variables.to_csv(
        RAW_DIR / "adult_variables.csv", index=False, encoding="utf-8-sig"
    )

    metadata = {
        "uci_id": getattr(adult.metadata, "uci_id", 2),
        "name": getattr(adult.metadata, "name", "Adult"),
        "repository_url": getattr(
            adult.metadata, "repository_url",
            "https://archive.ics.uci.edu/dataset/2/adult"
        ),
        "doi": "10.24432/C5XW20",
        "license": "CC BY 4.0",
        "download_method": "ucimlrepo.fetch_ucirepo(id=2)",
    }
    (RAW_DIR / "source_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=4), encoding="utf-8"
    )

    print("\nTAI DU LIEU THANH CONG")
    print("-" * 55)
    print(f"So dong: {len(full):,}")
    print(f"So cot dau vao: {X.shape[1]}")
    print(f"So cot nhan: {y.shape[1]}")
    print(f"Cac cot: {list(full.columns)}")
    print(f"\nDa luu du lieu tai: {RAW_DIR}")
    print("Luu y: day la ban raw, chua xu ly gia tri thieu.")


if __name__ == "__main__":
    main()
