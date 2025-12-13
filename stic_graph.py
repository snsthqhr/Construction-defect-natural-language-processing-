# stic_graph.py
# - 저장된 KLUE-BERT 분류 모델을 로드해서
# - train.csv를 8:2로 split한 VAL에 대해 예측 수행(trainer.predict)
# - F1 막대그래프 + Confusion Matrix(원본/정규화%)를 PNG로 저장
#
# 실행 예)
# (venv) > python stic_graph.py

import os
import numpy as np
import pandas as pd

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, classification_report

import joblib
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer


# =========================
# 0) 한글 폰트 설정 (Windows)
# =========================
def set_korean_font():
    # 맑은 고딕 우선
    candidates = [
        "C:/Windows/Fonts/malgun.ttf",
        "C:/Windows/Fonts/malgunbd.ttf",
        "C:/Windows/Fonts/gulim.ttc",
        "C:/Windows/Fonts/batang.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            font_name = fm.FontProperties(fname=path).get_name()
            mpl.rc("font", family=font_name)
            mpl.rcParams["axes.unicode_minus"] = False
            return
    # 폰트 파일을 못 찾으면 기본 폰트로 진행(한글 깨질 수 있음)
    mpl.rcParams["axes.unicode_minus"] = False


# =========================
# 1) 데이터 로드 & 확장(질문_1/질문_2)
# =========================
def make_q_cat_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    train.csv(질문_1, 질문_2, category) 형태를
    text/category 형태로 2배 확장
    """
    q1 = df[["질문_1", "category"]].rename(columns={"질문_1": "text"})
    q2 = df[["질문_2", "category"]].rename(columns={"질문_2": "text"})
    out = pd.concat([q1, q2], ignore_index=True)
    out = out.dropna(subset=["text", "category"])
    out["text"] = out["text"].astype(str)
    out["category"] = out["category"].astype(str)
    return out


# =========================
# 2) plot 함수들
# =========================
def save_f1_bar_png(y_true_labels, y_pred_labels, class_names, out_path="f1_score_by_category.png"):
    f1s = f1_score(y_true_labels, y_pred_labels, labels=class_names, average=None)

    plt.figure(figsize=(10, 5))
    x = np.arange(len(class_names))
    plt.bar(x, f1s)
    plt.xticks(x, class_names, rotation=25, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("F1-score")
    plt.title("하자 유형별 F1-score")
    # 값 표기
    for i, v in enumerate(f1s):
        plt.text(i, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"✅ 저장 완료: {out_path}")


def save_confusion_png(cm, class_names, out_path, title, normalize=False):
    """
    cm: confusion_matrix 결과 (이미 계산된 행렬)
    normalize=False: 원본 카운트
    normalize=True : 퍼센트(%), cm 값이 이미 0~100 기준이면 그대로 표기
    """
    plt.figure(figsize=(9, 7))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=25, ha="right")
    plt.yticks(tick_marks, class_names)

    # 셀 값 annotate
    thresh = cm.max() * 0.6 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if normalize:
                text = f"{cm[i, j]:.1f}%"
            else:
                text = str(int(cm[i, j]))
            plt.text(
                j, i, text,
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"✅ 저장 완료: {out_path}")


# =========================
# 3) 메인
# =========================
def main():
    set_korean_font()

    # ---- 경로 설정 (네 프로젝트에 맞게 필요시 수정) ----
    TRAIN_PATH = r"C:\Git\Construction-defect-natural-language-processing-\test_train_set\train.csv"
    MODEL_DIR  = r"./category_bert_model"   # trainer.save_model(save_dir) 했던 폴더
    LE_PATH    = os.path.join(MODEL_DIR, "label_encoder.pkl")

    MAX_LEN = 128
    TEST_SIZE = 0.2
    RANDOM_STATE = 42

    # ---- 데이터 로드 ----
    train_df = pd.read_csv(TRAIN_PATH)
    data = make_q_cat_df(train_df)

    # ---- 라벨 인코더 로드(권장) ----
    if not os.path.exists(LE_PATH):
        raise FileNotFoundError(
            f"label_encoder.pkl을 찾지 못했습니다: {LE_PATH}\n"
            f"먼저 학습 코드에서 le를 저장했는지 확인하세요."
        )
    le = joblib.load(LE_PATH)
    class_names = list(le.classes_)

    # ---- label 생성 ----
    data["label"] = le.transform(data["category"])

    # ---- train/val split (VAL 그래프용) ----
    train_split, val_split = train_test_split(
        data,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data["label"]
    )

    print(f"[ALL] {len(data)}  [TRAIN] {len(train_split)}  [VAL] {len(val_split)}")
    print("클래스:", class_names)

    # ---- 모델 & 토크나이저 로드 ----
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
        )

    val_ds = Dataset.from_pandas(val_split[["text", "label"]].reset_index(drop=True))
    val_ds = val_ds.map(tokenize_fn, batched=True)
    keep_cols = ["input_ids", "attention_mask", "label"]
    val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in keep_cols])
    val_ds.set_format("torch")

    # ---- 예측 (trainer.predict) ----
    trainer = Trainer(model=model, tokenizer=tokenizer)
    pred = trainer.predict(val_ds)

    val_logits = pred.predictions
    val_labels = pred.label_ids
    val_preds = np.argmax(val_logits, axis=-1)

    # ---- 수치 출력 ----
    acc = accuracy_score(val_labels, val_preds)
    print(f"\n[VAL Accuracy] {acc:.4f}")
    print("\n[VAL report]\n", classification_report(val_labels, val_preds, target_names=class_names))

    # ---- label -> class name 변환(그래프용) ----
    y_true = le.inverse_transform(val_labels)
    y_pred = le.inverse_transform(val_preds)

    # =========================
    # Figure 8: F1 막대 그래프
    # =========================
    save_f1_bar_png(y_true, y_pred, class_names, out_path="f1_score_by_category.png")

    # =========================
    # Figure 9: Confusion Matrix (원본)
    # =========================
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    save_confusion_png(
        cm,
        class_names,
        out_path="confusion_matrix_count.png",
        title="Confusion Matrix (Count)",
        normalize=False
    )

    # =========================
    # Figure 10: Confusion Matrix (정규화 %, 행 기준)
    #  - 각 True class 행의 합을 100%로 정규화
    # =========================
    cm_row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, cm_row_sum, out=np.zeros_like(cm, dtype=float), where=(cm_row_sum != 0)) * 100.0
    save_confusion_png(
        cm_norm,
        class_names,
        out_path="confusion_matrix_normalized.png",
        title="Confusion Matrix (Row-normalized %)",
        normalize=True
    )

    print("\n✅ 그래프 생성 완료!")
    print(" - f1_score_by_category.png (Figure 8)")
    print(" - confusion_matrix_count.png (Figure 9)")
    print(" - confusion_matrix_normalized.png (Figure 10)")


if __name__ == "__main__":
    main()
