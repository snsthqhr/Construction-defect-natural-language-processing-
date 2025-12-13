import os
from datetime import datetime
from openpyxl import Workbook

def save_report_xlsx(
    out_path: str,
    question: str,
    category: str,
    slots: dict,
    recommendations: list  # [{"sim":0.83,"text":"...","answers":[...]}]
):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "report"

    ws.append(["timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
    ws.append(["input_question", question])
    ws.append(["predicted_category", category])
    ws.append([])

    ws.append(["slot_key", "slot_value"])
    for k, v in slots.items():
        ws.append([k, v])
    ws.append([])

    ws.append(["rank", "similarity", "similar_question", "답변_1", "답변_2", "답변_3", "답변_4", "답변_5"])
    for i, rec in enumerate(recommendations, start=1):
        a = rec.get("answers", ["","","","",""])
        a = (a + [""]*5)[:5]
        ws.append([i, float(rec["sim"]), rec["text"], a[0], a[1], a[2], a[3], a[4]])

    wb.save(out_path)
    return out_path
