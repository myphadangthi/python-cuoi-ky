from io import BytesIO
from pathlib import Path
import matplotlib

matplotlib.use("Agg")  # Bắt buộc khi chạy trên server không có màn hình
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "abc-26.csv"


def load_stock_data() -> pd.DataFrame:
    cols = ["Mở cửa"] + [f"Phiên {i}" for i in range(2, 7)] + ["Đóng cửa"]
    df = pd.read_csv(DATA_PATH, header=None, names=cols)
    df.index = pd.date_range("2025-01-01", periods=len(df), name="Ngày")
    df["Cao nhất"] = df[cols].max(axis=1)
    df["Thấp nhất"] = df[cols].min(axis=1)
    df["Lợi suất (%)"] = df["Đóng cửa"].pct_change() * 100
    return df


def filter_stock_data(
    df: pd.DataFrame, start_date: str | None, end_date: str | None
) -> pd.DataFrame:
    s_date = start_date or "2025-01-01"
    e_date = end_date or df.index.max().strftime("%Y-%m-%d")
    if s_date > e_date:
        s_date, e_date = e_date, s_date
    filtered = df.loc[s_date:e_date].copy()
    return filtered if not filtered.empty else df.copy()


def compute_stock_stats(d: pd.DataFrame) -> dict:
    o, c = d["Mở cửa"], d["Đóng cửa"]
    return {
        "Số ngày": f"{len(d)}",
        "Giá mở cửa đầu kỳ": f"{o.iloc[0]:,.2f}",
        "Giá đóng cửa cuối kỳ": f"{c.iloc[-1]:,.2f}",
        "Giá cao nhất": f"{d['Cao nhất'].max():,.2f}",
        "Giá thấp nhất": f"{d['Thấp nhất'].min():,.2f}",
        "Giá đóng cửa trung bình": f"{c.mean():,.2f}",
        "Lợi suất cả kỳ (%)": f"{((c.iloc[-1] / o.iloc[0] - 1) * 100):.2f}%",
        "Độ lệch chuẩn lợi suất ngày (%)": (
            f"{d['Lợi suất (%)'].std():.2f}%" if len(d) > 1 else "0.00%"
        ),
    }


def render_stock_chart_png(
    start_date: str | None = None,
    end_date: str | None = None,
    view: str = "Nến",
    ma: int = 20,
    log_scale: bool = False,
) -> BytesIO:
    df = load_stock_data()
    d = filter_stock_data(df, start_date, end_date)
    o, c = d["Mở cửa"], d["Đóng cửa"]

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    if view == "Nến":
        color = np.where(c >= o, "tab:green", "tab:red")
        ax.vlines(d.index, d["Thấp nhất"], d["Cao nhất"], color=color, lw=1)
        ax.bar(d.index, (c - o).abs(), bottom=np.minimum(o, c), color=color, width=0.7)
    else:
        ax.plot(d.index, c, color="#0b5cad", lw=1.5, label="Đóng cửa")

    if ma and ma > 0:
        # Tính MA trên cả năm trước khi cắt khoảng lọc để không mất dữ liệu đầu kỳ
        ma_series = df["Đóng cửa"].rolling(ma).mean().loc[d.index]
        ax.plot(d.index, ma_series, "k--", lw=1.1, label=f"MA{ma}")
        ax.legend()

    ax.set(
        xlabel="Ngày",
        ylabel="Giá",
        title=f"Biểu đồ {view} - Mã cổ phiếu abc-26",
        yscale="log" if log_scale else "linear",
    )
    ax.grid(ls=":", alpha=0.6)
    fig.autofmt_xdate()
    fig.tight_layout()

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=140)
    plt.close(fig)  # Giải phóng RAM ngay sau khi vẽ
    buffer.seek(0)
    return buffer