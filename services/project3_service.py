from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ARTIFACT_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "cholesterol_models.joblib"
LABELS = ["Thiếu cân", "Bình thường", "Thừa cân", "Béo phì độ I", "Béo phì độ II", "Béo phì độ III"]


def load_health_artifact() -> dict:
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(f"Chưa tìm thấy model: {ARTIFACT_PATH}")
    return joblib.load(ARTIFACT_PATH)


def calc_bmi(height_cm: float, weight_kg: float) -> tuple[float, str]:
    bmi_val = weight_kg / (height_cm / 100.0) ** 2
    idx = int(np.searchsorted([18.5, 25.0, 30.0, 35.0, 40.0], bmi_val, side="right"))
    return round(float(bmi_val), 2), LABELS[idx]


def predict_cholesterol(height_cm: float, weight_kg: float, age: int) -> dict:
    artifact = load_health_artifact()
    bmi_val, bmi_label = calc_bmi(height_cm, weight_kg)
    model = artifact["models"]["chol ~ age + bmi"]

    input_df = pd.DataFrame({"age": [age], "bmi": [bmi_val]})
    chol_pred = float(model.predict(input_df)[0])

    b = artifact["bounds"]
    in_range = (b["age_min"] <= age <= b["age_max"]) and (b["bmi_min"] <= bmi_val <= b["bmi_max"])
    warning = None
    if not in_range:
        warning = (
            f"Lưu ý: Ngoài miền dữ liệu huấn luyện (tuổi {b['age_min']:.0f}–{b['age_max']:.0f}, "
            f"BMI {b['bmi_min']:.1f}–{b['bmi_max']:.1f}); kết quả chỉ mang tính tham khảo."
        )

    return {
        "bmi": bmi_val,
        "bmi_label": bmi_label,
        "chol": round(chol_pred, 2),
        "warning": warning,
    }