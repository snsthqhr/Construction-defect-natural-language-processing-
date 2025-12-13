import os
import numpy as np
import pandas as pd
import torch
import joblib
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel

from report_excel import save_report_xlsx

MODEL_DIR = "./category_bert_model"
INDEX_DIR = "./retrieval_index"
MAX_LEN = 128
TOPK = 3

# ✅ 너가 방금 겪은 에러: .trip() -> .strip()
# text = input(...).strip()

def mean_pooling(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts

@torch.no_grad()
def embed_query(text, tokenizer, model, device):
    enc = tokenizer([text], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
    out = model(**enc)
    pooled = mean_pooling(out.last_hidden_state, enc["attention_mask"])
    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
    return pooled.cpu().numpy()[0]

def predict_category(text, clf_tokenizer, clf_model, le, device):
    clf_model.eval()
    enc = clf_tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=MAX_LEN).to(device)
    with torch.no_grad():
        logits = clf_model(**enc).logits
        pred = torch.argmax(logits, dim=-1).cpu().numpy()[0]
    return le.inverse_transform([pred])[0]

def ask_slots():
    # 최소 3개만 받아도 답이 확 달라져
    loc = input("추가질문 1) 어디에서 발생하나요? (예: 거실 창가/침실/욕실 인접) > ").strip()
    when = input("추가질문 2) 언제부터/어떤 조건에서 심해지나요? (예: 입주 직후/비온 뒤/난방 후) > ").strip()
    symptom = input("추가질문 3) 물기/곰팡이/변색/냄새 동반 여부는? > ").strip()
    return {"위치": loc, "시점/조건": when, "동반증상": symptom}

def retrieve_topk(query_vec, bank_df, bank_embs, category=None, topk=3):
    # 카테고리별로만 추천하고 싶으면 필터
    if category is not None:
        mask = (bank_df["category"] == category).to_numpy()
        sub_df = bank_df[mask].reset_index(drop=True)
        sub_embs = bank_embs[mask]
        if len(sub_df) == 0:
            sub_df, sub_embs = bank_df, bank_embs
    else:
        sub_df, sub_embs = bank_df, bank_embs

    sims = sub_embs @ query_vec  # (N,) because embeddings are L2 normalized
    idx = np.argsort(-sims)[:topk]
    recs = []
    for i in idx:
        row = sub_df.iloc[int(i)]
        answers = [row.get(f"답변_{k}", "") for k in range(1, 6)]
        recs.append({"sim": float(sims[int(i)]), "text": row["text"], "answers": answers})
    return recs

def print_recommendations(recs):
    print("\n📌 유사 사례 기반 추천 (Top-%d)" % len(recs))
    for i, r in enumerate(recs, start=1):
        print(f"\n[{i}] 유사도: {r['sim']:.3f}")
        print(f" - 유사 질문: {r['text']}")
        for j, a in enumerate(r["answers"], start=1):
            if a and str(a).strip():
                print(f"   · 추천답변{j}: {a}")

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) 카테고리 분류 모델 로드
    le = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    clf_tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    clf_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)

    # 2) 검색(유사도) 인덱스 로드
    bank_df = pd.read_csv(os.path.join(INDEX_DIR, "retrieval_bank.csv"))
    bank_embs = np.load(os.path.join(INDEX_DIR, "embeddings.npy"))

    # 3) 검색 임베딩 모델(klue/bert-base) 로드
    retr_tokenizer = AutoTokenizer.from_pretrained("klue/bert-base")
    retr_model = AutoModel.from_pretrained("klue/bert-base").to(device).eval()

    print("=== AI 기반 하자 상담 챗봇 ===")
    print("종료하려면 'exit' 입력\n")

    while True:
        text = input("질문 입력 > ").strip()
        if text.lower() == "exit":
            break
        if not text:
            continue

        category = predict_category(text, clf_tokenizer, clf_model, le, device)
        print(f"\n✅ 예측된 하자 유형: [{category}]")

        # 슬롯(추가질문)
        slots = ask_slots()

        # 유사도 추천 (카테고리 내에서만 top-k)
        qvec = embed_query(text, retr_tokenizer, retr_model, device)
        recs = retrieve_topk(qvec, bank_df, bank_embs, category=category, topk=TOPK)
        print_recommendations(recs)

        # 엑셀 보고서 저장
        out_xlsx = "./reports/defect_report.xlsx"
        save_report_xlsx(out_xlsx, text, category, slots, recs)
        print(f"\n📄 엑셀 보고서 저장 완료: {out_xlsx}\n")

if __name__ == "__main__":
    main()
