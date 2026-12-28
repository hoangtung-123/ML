from pathlib import Path
from typing import Any

import json
import math
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ==========================================
# 1. ĐƯỜNG DẪN VÀ CẤU HÌNH
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models"

CONFIG_PATH = MODEL_DIR / "best_model_config.json"


# ==========================================
# 2. KHỞI TẠO FASTAPI
# ==========================================

app = FastAPI(
    title="Adult Income Classification API",
    description=(
        "API demo phân loại thu nhập Adult "
        "sử dụng Logistic Regression."
    ),
    version="1.0.0"
)


# ==========================================
# 3. SCHEMA REQUEST
# ==========================================

class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(
        ...,
        description="Các đặc trưng đầu vào của Adult Dataset"
    )


# ==========================================
# 4. BIẾN LƯU MODEL
# ==========================================

model_package = None
model = None
feature_columns = None
selected_threshold = None
selected_model_name = None


# ==========================================
# 5. LOAD MODEL
# ==========================================

def load_model():
    global model_package
    global model
    global feature_columns
    global selected_threshold
    global selected_model_name

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            "Không tìm thấy best_model_config.json"
        )

    with open(CONFIG_PATH, encoding="utf-8") as f:
        config = json.load(f)

    selected_model_name = config["selected_model"]
    selected_threshold = float(
        config["selected_threshold"]
    )

    model_path = (
        MODEL_DIR / f"{selected_model_name}.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy model: {model_path}"
        )

    model_package = joblib.load(model_path)

    model = model_package["pipeline"]
    feature_columns = model_package["features"]


from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield

app = FastAPI(
    title="Adult Income Classification API",
    description="API demo phân loại thu nhập Adult sử dụng Logistic Regression.",
    version="1.0.0",
    lifespan=lifespan
)


# ==========================================
# 6. VALIDATE INPUT
# ==========================================

NUMERIC_COLUMNS = {
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week"
}


def validate_features(input_features):
    missing = [
        col for col in feature_columns
        if col not in input_features
    ]

    if missing:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Thiếu đặc trưng đầu vào",
                "missing_features": missing
            }
        )

    cleaned = {}

    for col in feature_columns:
        value = input_features[col]

        if value is None or str(value).strip() == "":
            raise HTTPException(
                status_code=422,
                detail=f"Giá trị {col} không được để trống"
            )

        if col in NUMERIC_COLUMNS:
            try:
                value = float(value)
            except (ValueError, TypeError):
                raise HTTPException(
                    status_code=422,
                    detail=f"{col} phải là dữ liệu số"
                )

            if not math.isfinite(value):
                raise HTTPException(
                    status_code=422,
                    detail=f"{col} không hợp lệ"
                )

            if value < 0:
                raise HTTPException(
                    status_code=422,
                    detail=f"{col} không được âm"
                )

            if col == "age" and not 17 <= value <= 100:
                raise HTTPException(
                    status_code=422,
                    detail="age phải nằm trong khoảng 17–100"
                )

            if col == "education-num" and not 1 <= value <= 16:
                raise HTTPException(
                    status_code=422,
                    detail="education-num phải nằm trong khoảng 1–16"
                )

            if col == "hours-per-week" and not 1 <= value <= 99:
                raise HTTPException(
                    status_code=422,
                    detail="hours-per-week phải nằm trong khoảng 1–99"
                )

        else:
            value = str(value).strip()

        if col not in NUMERIC_COLUMNS and value not in known_categories().get(col, [value]):
            raise HTTPException(
                status_code=422,
                detail=f"Giá trị {col} không có trong dữ liệu huấn luyện: {value}"
            )

        cleaned[col] = value

    return cleaned


def known_categories():
    """Danh mục mà OneHotEncoder đã học từ tập Train."""
    preprocessor = model.named_steps["preprocessor"]
    columns = next(
        cols for name, _, cols in preprocessor.transformers_
        if name == "categorical"
    )
    encoder = preprocessor.named_transformers_["categorical"].named_steps["onehot"]
    return {c: list(v) for c, v in zip(columns, encoder.categories_)}


# ==========================================
# 7. API HEALTH CHECK
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Adult Income Classification API",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# ==========================================
# 8. API DỰ ĐOÁN
# ==========================================

@app.post("/api/demo-score")
def demo_score(request: PredictionRequest):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model chưa được tải"
        )

    cleaned = validate_features(request.features)

    input_df = pd.DataFrame(
        [cleaned],
        columns=feature_columns
    )

    try:
        probabilities = model.predict_proba(input_df)[0]

        positive_index = list(model.classes_).index(">50K")

        probability_positive = float(
            probabilities[positive_index]
        )

        if probability_positive >= selected_threshold:
            prediction = ">50K"
        else:
            prediction = "<=50K"

        return {
            "success": True,
            "model": selected_model_name,
            "prediction": prediction,
            "probability_over_50K": round(
                probability_positive, 6
            ),
            "probability_under_or_equal_50K": round(
                1 - probability_positive, 6
            ),
            "threshold": selected_threshold,
            "disclaimer": (
                "Kết quả chỉ phục vụ học tập và nghiên cứu. "
                "Không sử dụng cho quyết định tuyển dụng "
                "hoặc tín dụng."
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi khi dự đoán: {str(error)}"
        )