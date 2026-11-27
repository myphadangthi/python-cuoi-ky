from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from services.project2_service import (
    compute_stock_stats,
    filter_stock_data,
    load_stock_data,
    render_stock_chart_png,
)
from services.project3_service import (
    calc_bmi,
    load_health_artifact,
    predict_cholesterol,
)
from services.project4_service import PERIOD_LABELS, load_macro_data

app = FastAPI(title="Bai cuoi ky Python Nang Cao")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context={"active_page": "home"},
    )


@app.get("/du-an-1", response_class=HTMLResponse)
async def page_1(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="page1.html",
        context={"active_page": "page1"},
    )


@app.get("/du-an-2", response_class=HTMLResponse)
async def page_2(
    request: Request,
    start_date: str | None = None,
    end_date: str | None = None,
    view: str = "Nến",
    ma: int = 20,
    log_scale: bool = False,
):
    df = load_stock_data()
    min_date = df.index.min().strftime("%Y-%m-%d")
    max_date = df.index.max().strftime("%Y-%m-%d")
    s_date = start_date or min_date
    e_date = end_date or max_date

    filtered = filter_stock_data(df, s_date, e_date)
    stats = compute_stock_stats(filtered)

    table_df = filtered.reset_index()
    table_df["Ngày"] = table_df["Ngày"].dt.strftime("%Y-%m-%d")

    return templates.TemplateResponse(
        request=request,
        name="page2.html",
        context={
            "active_page": "page2",
            "start_date": s_date,
            "end_date": e_date,
            "min_date": min_date,
            "max_date": max_date,
            "view": view,
            "ma": ma,
            "log_scale": log_scale,
            "stats": stats,
            "rows": table_df.to_dict(orient="records"),
        },
    )


@app.get("/charts/stock.png")
async def chart_stock(
    start_date: str | None = None,
    end_date: str | None = None,
    view: str = "Nến",
    ma: int = 20,
    log_scale: bool = False,
):
    image = render_stock_chart_png(start_date, end_date, view, ma, log_scale)
    return StreamingResponse(
        image,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/du-an-3", response_class=HTMLResponse)
async def page_3(
    request: Request,
    b_height: float = 165.0,
    b_weight: float = 50.0,
    c_height: float = 165.0,
    c_weight: float = 50.0,
    c_age: int = 25,
):
    artifact = load_health_artifact()
    bmi_val, bmi_label = calc_bmi(b_height, b_weight)
    chol_res = predict_cholesterol(c_height, c_weight, c_age)

    return templates.TemplateResponse(
        request=request,
        name="page3.html",
        context={
            "active_page": "page3",
            "b_height": b_height,
            "b_weight": b_weight,
            "c_height": c_height,
            "c_weight": c_weight,
            "c_age": c_age,
            "bmi_res": {"bmi": bmi_val, "label": bmi_label},
            "chol_res": chol_res,
            "summaries": artifact["summaries"],
        },
    )


@app.get("/du-an-4", response_class=HTMLResponse)
async def page_4(request: Request, period: str | None = None):
    macro = load_macro_data()
    common = macro["common"]
    if period and period in PERIOD_LABELS:
        filtered = common[common["Giai đoạn"] == period]
    else:
        filtered = common

    return templates.TemplateResponse(
        request=request,
        name="page4.html",
        context={
            "active_page": "page4",
            "corr": macro["corr"],
            "desc_rows": macro["desc_rows"],
            "period_rows": macro["period_rows"],
            "period_labels": PERIOD_LABELS,
            "selected_period": period or "",
            "data_rows": filtered.to_dict(orient="records"),
        },
    )


@app.get("/health")
async def health():
    return {"status": "ok"}