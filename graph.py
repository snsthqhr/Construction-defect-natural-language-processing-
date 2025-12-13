import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import matplotlib.font_manager as fm
import matplotlib as mpl

# =========================
# 1. 한글 폰트 설정 (Windows)
# =========================
font_path = "C:/Windows/Fonts/malgun.ttf"  # 맑은 고딕
font_name = fm.FontProperties(fname=font_path).get_name()
mpl.rc("font", family=font_name)
mpl.rcParams["axes.unicode_minus"] = False  # 마이너스 기호 깨짐 방지

# =========================
# 2. 예측 결과 준비
# =========================
# 실제 실험에서 얻은 y_true, y_pred를 여기에 넣어야 함
# (아래는 예시 형식, 반드시 네 실제 값으로 교체)

y_true = [
    "마감하자", "마감하자", "마감재", "시공", "인테리어",
    "마감재", "기타", "시공", "마감재", "인테리어"
]

y_pred = [
    "마감하자", "마감재", "마감재", "시공", "인테리어",
    "마감재", "기타", "시공", "마감하자", "인테리어"
]

labels = [
    "건축구조",
    "기타",
    "마감재",
    "마감하자",
    "시공",
    "인테리어",
    "타 마감하자"
]

# =========================
# 3. Confusion Matrix 계산
# =========================
cm = confusion_matrix(y_true, y_pred, labels=labels)

# =========================
# 4. Confusion Matrix 시각화
# =========================
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix of Defect Type Classification")

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

print("✅ confusion_matrix.png 저장 완료")
