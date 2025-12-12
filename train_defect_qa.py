"""
AI 기반 하자 판별 및 보고 시스템 - 텍스트 분류 (질문 → category)
- train.csv 로 학습
- test.csv 로 최종 성능 평가
- 보고서 'solution', '실험 절차'에 그대로 가져다 쓸 수 있는 코드
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

# =========================
# 0. 파일 경로 설정
# =========================
TRAIN_PATH = "C:\\Git\\Construction-defect-natural-language-processing-\\test_train_set\\train.csv"
TEST_PATH  = "C:\\Git\\Construction-defect-natural-language-processing-\\test_train_set\\test.csv"

# =========================
# 1. 데이터 로드
# =========================
train_df = pd.read_csv(TRAIN_PATH)
test_df  = pd.read_csv(TEST_PATH)

print("[train] shape:", train_df.shape)
print("[test ] shape:", test_df.shape)
print("train columns:", train_df.columns)

# 질문_1, 질문_2 둘 다 학습에 사용 (데이터 두 배로 확장)
def make_q_cat_df(df):
    q1 = df[["질문_1", "category"]].rename(columns={"질문_1": "text"})
    q2 = df[["질문_2", "category"]].rename(columns={"질문_2": "text"})
    return pd.concat([q1, q2], ignore_index=True).dropna(subset=["text", "category"])

train_q = make_q_cat_df(train_df)
test_q  = make_q_cat_df(test_df)

print("train samples:", len(train_q))
print("test  samples:", len(test_q))
print("카테고리 목록:", train_q["category"].unique())

# =========================
# 2. 레이블 인코딩
# =========================
le = LabelEncoder()
train_q["label"] = le.fit_transform(train_q["category"])
test_q["label"]  = le.transform(test_q["category"])

num_labels = len(le.classes_)
print("라벨 수:", num_labels)
print("라벨 매핑:", dict(zip(le.classes_, range(num_labels))))

train_dataset = Dataset.from_pandas(train_q[["text", "label"]])
test_dataset  = Dataset.from_pandas(test_q[["text", "label"]])

# =========================
# 3. 토크나이저 & 모델 (KLUE-BERT)
# =========================
MODEL_NAME = "klue/bert-base"   # 한국어 BERT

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
test_dataset  = test_dataset.map(tokenize_fn, batched=True)

keep_cols = ["input_ids", "attention_mask", "label"]
train_dataset = train_dataset.remove_columns(
    [c for c in train_dataset.column_names if c not in keep_cols]
)
test_dataset = test_dataset.remove_columns(
    [c for c in test_dataset.column_names if c not in keep_cols]
)

train_dataset.set_format("torch")
test_dataset.set_format("torch")

# =========================
# 4. 학습 설정
# =========================
training_args = TrainingArguments(
    output_dir="./results_category",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    evaluation_strategy="epoch",   # train 중간에 검증
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_dir="./logs",
    logging_steps=100,
)

# 간단 accuracy / F1 계산용
from datasets import load_metric
acc_metric = load_metric("accuracy")
f1_metric  = load_metric("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = acc_metric.compute(predictions=preds, references=labels)["accuracy"]
    f1_macro = f1_metric.compute(
        predictions=preds, references=labels, average="macro"
    )["f1"]
    return {"accuracy": acc, "f1_macro": f1_macro}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,   # 학습 중 평가는 test 대신 train 일부를 써도 됨
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# =========================
# 5. 학습
# =========================
trainer.train()

# =========================
# 6. 테스트 세트에서 성능 평가
# =========================
pred_output = trainer.predict(test_dataset)
test_logits = pred_output.predictions
test_labels = pred_output.label_ids
test_preds  = np.argmax(test_logits, axis=-1)

print("\n[TEST 정확도]", accuracy_score(test_labels, test_preds))
print("\n[TEST 상세 보고서]")
print(classification_report(test_labels, test_preds, target_names=le.classes_))

# =========================
# 7. 모델 & 라벨 인코더 저장
# =========================
save_dir = "./category_bert_model"
os.makedirs(save_dir, exist_ok=True)
trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)

import joblib
joblib.dump(le, os.path.join(save_dir, "label_encoder.pkl"))

print("\n모델 저장 완료:", save_dir)

# =========================
# 8. 새로운 질문에 대한 예측 함수
# =========================
def predict_category(text: str) -> str:
    model.eval()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
    )
    import torch
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        pred = torch.argmax(logits, dim=-1).cpu().numpy()[0]
    return le.inverse_transform([pred])[0]

# 예시
print("\n예측 예시:")
print("질문: 철골구조의 장점이 뭐야? ->", predict_category("철골구조의 장점이 뭐야?"))
