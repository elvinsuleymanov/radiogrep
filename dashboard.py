"""Excel dashboard helper — KPI panel, alarm log, KPI trend.

Used by 5_realtime.py to append alarm rows. The KPI panel & trend sheets are
written/refreshed by `update_kpi`.
"""
from __future__ import annotations

import datetime as dt
import os
from typing import Optional

import openpyxl
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill

KPI_SHEET = "KPI Panel"
ALARM_SHEET = "Alarm Jurnalı"
TREND_SHEET = "KPI Trend"

KPI_HEADERS = ["KPI", "Value", "Target"]
ALARM_HEADERS = ["Vaxt", "Ehtimal", "Status", "Güc (dBm)", "Latency (ms)"]
TREND_HEADERS = ["Tarix", "DR (%)", "FAR (%)", "F1", "AUC"]


def _ensure_workbook(path: str) -> Workbook:
    if os.path.exists(path):
        return openpyxl.load_workbook(path)
    wb = Workbook()
    wb.remove(wb.active)
    for name, headers in (
        (KPI_SHEET, KPI_HEADERS),
        (ALARM_SHEET, ALARM_HEADERS),
        (TREND_SHEET, TREND_HEADERS),
    ):
        ws = wb.create_sheet(name)
        ws.append(headers)
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill("solid", fgColor="DDDDDD")
            cell.alignment = Alignment(horizontal="center")
    return wb


def append_alarm(
    path: str,
    probability: float,
    status: str,
    rssi_dbm: float,
    latency_ms: float,
    timestamp: Optional[dt.datetime] = None,
) -> None:
    wb = _ensure_workbook(path)
    ws = wb[ALARM_SHEET]
    ts = (timestamp or dt.datetime.now()).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    ws.append([ts, round(probability, 4), status, round(rssi_dbm, 2), round(latency_ms, 2)])
    wb.save(path)


def update_kpi(
    path: str,
    dr: float,
    far: float,
    f1: float,
    auc: float,
    mttd_ms: Optional[float] = None,
    coverage: Optional[float] = None,
) -> None:
    wb = _ensure_workbook(path)
    ws = wb[KPI_SHEET]
    ws.delete_rows(2, ws.max_row)
    rows = [
        ("DR (%)", round(dr * 100, 2), "> 90"),
        ("FAR (%)", round(far * 100, 2), "< 5"),
        ("F1", round(f1, 3), "> 0.90"),
        ("AUC", round(auc, 3), "> 0.95"),
    ]
    if mttd_ms is not None:
        rows.append(("MTTD (ms)", round(mttd_ms, 1), "< 172"))
    if coverage is not None:
        rows.append(("Coverage (%)", round(coverage * 100, 2), "> 95"))
    for r in rows:
        ws.append(r)

    trend = wb[TREND_SHEET]
    trend.append([
        dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        round(dr * 100, 2),
        round(far * 100, 2),
        round(f1, 3),
        round(auc, 3),
    ])
    _refresh_trend_chart(trend)
    wb.save(path)


def _refresh_trend_chart(ws) -> None:
    if ws.max_row < 3:
        return
    for img in list(ws._charts):
        ws._charts.remove(img)
    chart = LineChart()
    chart.title = "KPI Trend"
    chart.y_axis.title = "Value"
    chart.x_axis.title = "Date"
    data = Reference(ws, min_col=2, max_col=5, min_row=1, max_row=ws.max_row)
    cats = Reference(ws, min_col=1, min_row=2, max_row=ws.max_row)
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    chart.width = 18
    chart.height = 9
    ws.add_chart(chart, "G2")
