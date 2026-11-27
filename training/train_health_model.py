from pathlib import Path
import joblib
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "health.csv"
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "cholesterol_models.joblib"

CASES = {
    "chol ~ age": ["age"],
    "chol ~ bmi": ["bmi"],
    "chol ~ age + bmi": ["age", "bmi"],
}


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    models = {}
    summaries = []

    for name, features in CASES.items():
        m = LinearRegression().fit(df[features], df["chol"])
        eq_terms = " ".join(f"{c:+.3f}·{x}" for c, x in zip(m.coef_, features))
        r2 = float(m.score(df[features], df["chol"]))
        models[name] = m
        summaries.append(
            {
                "name": name,
                "equation": f"chol = {m.intercept_:.3f} {eq_terms}",
                "r2": round(r2, 3),
            }
        )

    artifact = {
        "models": models,
        "summaries": summaries,
        "corr": df[["age", "bmi", "chol"]].corr().round(3).to_dict(),
        "bounds": {
            "age_min": float(df["age"].min()),
            "age_max": float(df["age"].max()),
            "bmi_min": float(df["bmi"].min()),
            "bmi_max": float(df["bmi"].max()),
        },
        "sklearn_version": sklearn.__version__,
    }

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, ARTIFACT_PATH, compress=3)
    print(f"Đã lưu artifact thành công tại: {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()