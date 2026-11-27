from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
GDP_PATH = DATA_DIR / "vietnam_gdp_growth_1985_2024.csv"
INF_PATH = DATA_DIR / "vietnam_inflation_1996_2024.csv"

PERIOD_LABELS = ["1996-2000", "2001-2007", "2008-2011", "2012-2019", "2020-2024"]


def load_macro_data() -> dict:
    gdp = pd.read_csv(GDP_PATH).set_axis(["Năm", "Tăng trưởng GDP (%)"], axis=1)
    inf = pd.read_csv(INF_PATH).set_axis(["Năm", "Lạm phát (%)"], axis=1)
    df = gdp.merge(inf, on="Năm", how="left")
    common = df.dropna().copy()
    common["Năm"] = common["Năm"].astype(int)

    # 1. Thống kê mô tả 29 năm chung (1996-2024)
    desc = common[["Tăng trưởng GDP (%)", "Lạm phát (%)"]].describe().round(2)
    desc.index = ["Số năm", "Trung bình", "Độ lệch chuẩn", "Nhỏ nhất", "Q1 (25%)", "Trung vị (50%)", "Q3 (75%)", "Lớn nhất"]
    desc_rows = [
        {
            "metric": idx,
            "gdp": f"{row['Tăng trưởng GDP (%)']:.2f}",
            "inf": f"{row['Lạm phát (%)']:.2f}",
        }
        for idx, row in desc.iterrows()
    ]

    # 2. Phân chia giai đoạn và tính trung bình
    common["Giai đoạn"] = pd.cut(
        common["Năm"],
        bins=[1995, 2000, 2007, 2011, 2019, 2024],
        labels=PERIOD_LABELS,
    )
    period_mean = (
        common.groupby("Giai đoạn", observed=True)[["Tăng trưởng GDP (%)", "Lạm phát (%)"]]
        .mean()
        .round(2)
        .reset_index()
    )

    corr_val = round(float(common["Lạm phát (%)"].corr(common["Tăng trưởng GDP (%)"])), 2)

    return {
        "common": common,
        "desc_rows": desc_rows,
        "period_rows": period_mean.to_dict(orient="records"),
        "corr": corr_val,
    }