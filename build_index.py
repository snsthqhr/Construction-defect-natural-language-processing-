import os, json
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

TRAIN_PATH = r"C:\Git\Construction-defect-natural-language-processing-\test_train_set\train.csv"
MODEL_NAME = "klue/bert-base"
OUT_DIR = "./retrieval_index"
MAX_LEN = 128
BATCH = 32

def mean_pooling(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts

def make_retrieval_df(df: pd.DataFrame):
    rows = []
    for _, r in df.iterrows():
        for col in ["질문_1", "질문_2"]:
            q = r.get(col, None)
            if pd.isna(q) or q is None:
                continue
            rows.append({
                "text": str(q),
                "category": r["category"],
                "답변_1": r.get("답변_1", ""),
                "답변_2": r.get("답변_2", ""),
                "답변_3": r.get("답변_3", ""),
                "답변_4": r.get("답변_4", ""),
                "답변_5": r.get("답변_5", ""),
            })
    return pd.DataFrame(rows)

@torch.no_grad()
def embed_texts(texts, tokenizer, model, device):
    embs = []
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i+BATCH]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
        out = model(**enc)
        pooled = mean_pooling(out.last_hidden_state, enc["attention_mask"])
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        embs.append(pooled.cpu().numpy())
    return np.vstack(embs)

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(TRAIN_PATH)
    retr_df = make_retrieval_df(df)
    retr_df.to_csv(os.path.join(OUT_DIR, "retrieval_bank.csv"), index=False, encoding="utf-8-sig")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    texts = retr_df["text"].tolist()
    embs = embed_texts(texts, tokenizer, model, device)
    np.save(os.path.join(OUT_DIR, "embeddings.npy"), embs)

    meta = {"model_name": MODEL_NAME, "max_len": MAX_LEN, "count": len(texts)}
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("✅ 인덱스 생성 완료:", OUT_DIR, "rows =", len(texts))

if __name__ == "__main__":
    main()
