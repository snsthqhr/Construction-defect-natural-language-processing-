"""
AI 기반 하자 판별 및 보고 시스템 - 텍스트 분류 부분
보고서의 'solution' 섹션에 해당하는 코드 예시
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

# =========================
# 1. 데이터 로드 및 구성
# =========================
DATA_PATH = "C:\Git\Construction-defect-natural-language-processing-\test_train_set\test.csv"   # 파일 경로 맞게 수정

df = pd.read_csv(DATA_PATH)

# 우리가 볼 칼럼 확인 (디버깅용)
print(df.columns)

# 질문_1, 질문_2를 각각 독립 샘플로 사용 (데이터 2배 확장)
q1 = df[["질문_1", "category"]].rename(columns={"질문_1": "text"})
q2 = df[["질문_2", "category"]].rename(columns={"질문_2": "text"})
df_all = pd.concat([q1, q2], ignore_index=True)

# 결측치 제거
df_all = df_all.dropna(subset=["text", "category"]).reset_index(drop=True)

print("전체 샘플 수 :", len(df_all))
print("카테고리 분포:")
print(df_all["category"].value_counts())

# =========================
# 2. 레이블 인코딩
# =========================
le = LabelEncoder()
df_all["label"] = le.fit_transform(df_all["category"])

num_labels = len(le.classes_)
print("라벨 수 :", num_labels)
print("라벨 매핑 :", dict(zip(le.classes_, range(num_labels))))

# =========================
# 3. train / valid 분리
# =========================
train_df, valid_df = train_test_split(
    df_all[["text", "label"]],
    test_size=0.1,
    random_state=42,
    stratify=df_all["label"]
)

train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
valid_dataset = Dataset.from_pandas(valid_df.reset_index(drop=True))

# =========================
# 4. 토크나이저 & 모델 (KLUE-BERT)
# =========================
MODEL_NAME = "klue/bert-base"   # 인터넷 가능 환경에서 다운로드됨

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels
)

MAX_LEN = 128

def tokenize_fn(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
    )

train_dataset = train_dataset.map(tokenize_fn, batched=True)
valid_dataset = valid_dataset.map(tokenize_fn, batched=True)

keep_cols = ["input_ids", "attention_mask", "label"]
train_dataset = train_dataset.remove_columns(
    [c for c in train_dataset.column_names if c not in keep_cols]
)
valid_dataset = valid_dataset.remove_columns(
    [c for c in valid_dataset.column_names if c not in keep_cols]
)

train_dataset.set_format("torch")
valid_dataset.set_format("torch")

# =========================
# 5. 학습 설정 (보고서의 학습 절차 부분)
# =========================
training_args = TrainingArguments(
    output_dir="./results_category",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_dir="./logs",
    logging_steps=100,
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    from datasets import load_metric
    acc_metric = load_metric("accuracy")
    f1_metric = load_metric("f1")
    acc = acc_metric.compute(predictions=preds, references=labels)["accuracy"]
    f1_macro = f1_metric.compute(
        predictions=preds, references=labels, average="macro"
    )["f1"]
    return {"accuracy": acc, "f1_macro": f1_macro}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# =========================
# 6. 학습 진행
# =========================
trainer.train()

# Validation set에 대해 정밀도/재현율/F1 보고
pred_output = trainer.predict(valid_dataset)
preds = np.argmax(pred_output.predictions, axis=-1)
y_true = pred_output.label_ids

print("\n[Validation Classification Report]")
print(classification_report(y_true, preds, target_names=le.classes_))

# =========================
# 7. 모델 & 라벨 저장
# =========================
os.makedirs("./category_model", exist_ok=True)
trainer.save_model("./category_model")
tokenizer.save_pretrained("./category_model")

import joblib
joblib.dump(le, "./category_label_encoder.pkl")

print("모델 및 라벨 인코더 저장 완료.")

# =========================
# 8. 추론 함수 (새 질문 → 카테고리 예측)
# =========================
def predict_category(text: str) -> str:
    """단일 질문 문장에 대해 카테고리 예측"""
    model.eval()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
    )
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        pred = torch.argmax(logits, dim=-1).cpu().numpy()[0]
    return le.inverse_transform([pred])[0]

# 간단 테스트
print(predict_category("철골 구조의 장점이 뭐야?"))
