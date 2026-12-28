"""
Kiem tra co ban bo du lieu Adult da tai.
Chay tu thu muc goc du an:
    python -m src.inspect_data
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "adult_full.csv"
OUT_DIR = ROOT / "reports" / "results"


def main():
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            "Chua co data/raw/adult_full.csv. Hay chay python -m src.data_loader truoc."
        )

    df = pd.read_csv(RAW_FILE)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    target_col = df.columns[-1]
    lines = [
        "PROJECT 14 - ADULT DATA PROFILE",
        "=" * 60,
        f"So dong: {df.shape[0]:,}",
        f"So cot tong: {df.shape[1]}",
        f"So cot dac trung: {df.shape[1] - 1}",
        f"Cot nhan: {target_col}",
        "",
        "DANH SACH COT VA KIEU DU LIEU",
        df.dtypes.to_string(),
        "",
        "GIA TRI THIEU THEO PANDAS (NaN)",
        df.isna().sum().to_string(),
        "",
        "SO LUONG GIA TRI '?' THEO COT",
        df.astype("string").eq("?").sum().to_string(),
        "",
        "PHAN BO NHAN",
        df[target_col].value_counts(dropna=False).to_string(),
        "",
        "TY LE NHAN (%)",
        (df[target_col].value_counts(normalize=True, dropna=False) * 100)
            .round(2).astype(str).add("%").to_string(),
        "",
        "THONG KE MO TA",
        df.describe(include="all").transpose().to_string(),
    ]

    report = "\n".join(lines)
    output = OUT_DIR / "adult_data_profile.txt"
    output.write_text(report, encoding="utf-8")

    print(report)
    print(f"\nDa luu bao cao kiem tra: {output}")


if __name__ == "__main__":
    main()
