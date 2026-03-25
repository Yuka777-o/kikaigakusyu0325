"""
離職予測 機械学習モデル
GCI 最終課題 - I社の離職データを用いた分析

目的変数: Attrition (Yes/No)
"""

# ============================================================
# 0. ライブラリのインポート
# ============================================================
import wandb
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = ['IPAexGothic', 'DejaVu Sans']
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 1. シード値を固定する（リーク防止）
# ============================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ============================================================
# wandb: 実験トラッキングの初期化
# ============================================================
wandb.init(
    project="gci-attrition",   # プロジェクト名（wandb上で管理される名前）
    name="3model-comparison",  # 今回のrun名
    config={                   # 記録しておきたいハイパーパラメータ
        "seed": SEED,
        "test_size": 0.2,
        "lgbm_n_estimators": 50,
        "lgbm_learning_rate": 0.05,
    }
)

# ============================================================
# 2. データ読み込み
# ============================================================
df = pd.read_csv("/home/ogasawara/educ_ml/gci/data.csv")
print(f"データ形状: {df.shape}")
print(f"\n目的変数 Attrition の分布:")
print(df["Attrition"].value_counts())
print(f"\nAttrition 不均衡率: {df['Attrition'].value_counts(normalize=True).to_dict()}")

# ============================================================
# 3. 前処理
# ============================================================
# 目的変数を 0/1 に変換 (Yes=1, No=0)
df["Attrition"] = (df["Attrition"] == "Yes").astype(int)

# --- 落とすべき列 ---
drop_cols = [
    "EmployeeNumber",   # ID列
    "EmployeeCount",    # 定数列
    "StandardHours",    # 定数列
    "Over18",           # 定数列
]
df = df.drop(columns=drop_cols, errors="ignore")

# ============================================================
# 4. 特徴量エンジニアリング
# ============================================================
# --- 追加特徴量（仮説ベース） ---
# 仮説: パフォーマンスが高いのに報酬が低い従業員は離職しやすい
df["PerformanceToPayRatio"] = df["PerformanceIndex"] / (df["MonthlyIncome"] + 1)

# 仮説: 昇進してから時間が経っている従業員は不満を持ちやすい
df["CareerStagnationIndex"] = df["YearsSinceLastPromotion"] / (df["YearsAtCompany"] + 1)

# 仮説: 高パフォーマーで給与が低い人は離職リスクが高い
median_income = df["MonthlyIncome"].median()
top_performer_threshold = df["PerformanceIndex"].quantile(0.75)
df["IsUnderpaidHighPerformer"] = (
    (df["PerformanceIndex"] >= top_performer_threshold) &
    (df["MonthlyIncome"] < median_income)
).astype(int)

print("\n追加特徴量を作成しました: PerformanceToPayRatio, CareerStagnationIndex, IsUnderpaidHighPerformer")

# ============================================================
# 5. カテゴリ変数のエンコーディング
# ============================================================
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
print(f"\nカテゴリ変数: {cat_cols}")

# Label Encoding（今回はシンプルに適用）
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

# ============================================================
# 6. 特徴量と目的変数の分割
# ============================================================
target = "Attrition"

# --- ベースライン特徴量（直感的・説明しやすい特徴量） ---
baseline_features = [
    "Age", "MonthlyIncome", "YearsAtCompany", "YearsSinceLastPromotion",
    "OverTime", "WorkLifeBalance", "JobSatisfaction", "StressRating",
    "PerformanceIndex", "PerformanceRating"
]

# --- 拡張特徴量（上記 + エンジニアリング特徴量） ---
extended_features = baseline_features + [
    "PerformanceToPayRatio", "CareerStagnationIndex", "IsUnderpaidHighPerformer",
    "Incentive", "DistanceFromHome", "Department", "JobRole",
    "MaritalStatus", "BusinessTravel", "NumCompaniesWorked", "TotalWorkingYears",
    "TrainingTimesLastYear", "EnvironmentSatisfaction", "RelationshipSatisfaction",
    "JobLevel", "JobInvolvement", "Gender", "Education", "HowToEmploy",
    "RemoteWork", "FlexibleWork", "ExtendedLeave"
]

X_base = df[baseline_features]
X_ext  = df[extended_features]
y = df[target]

print(f"\n目的変数 (Attrition=1) の割合: {y.mean():.2%}")
print(f"ベースライン特徴量数: {X_base.shape[1]}")
print(f"拡張特徴量数: {X_ext.shape[1]}")

# ============================================================
# 7. Train / Test 分割（stratify で不均衡を保持）
# ============================================================
X_base_train, X_base_test, y_train, y_test = train_test_split(
    X_base, y, test_size=0.2, random_state=SEED, stratify=y
)
X_ext_train, X_ext_test, _, _ = train_test_split(
    X_ext, y, test_size=0.2, random_state=SEED, stratify=y
)

print(f"\nTrain: {len(X_base_train)}, Test: {len(X_base_test)}")
print(f"Train Attrition率: {y_train.mean():.2%}, Test Attrition率: {y_test.mean():.2%}")

# ============================================================
# 8. 評価関数を定義
# ============================================================
def evaluate_model(model_name, y_true, y_pred, y_proba):
    """評価指標を計算して表示"""
    result = {
        "Model": model_name,
        "Accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "F1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
        "ROC-AUC":   round(roc_auc_score(y_true, y_proba), 4),
    }
    print(f"\n{'='*50}")
    print(f"【{model_name}】")
    for k, v in result.items():
        if k != "Model":
            print(f"  {k:12s}: {v}")

    # wandb にスコアをログ（モデル名をプレフィックスにして区別）
    prefix = model_name.replace(" ", "_").replace("(", "").replace(")", "")
    wandb.log({
        f"{prefix}/Accuracy":  result["Accuracy"],
        f"{prefix}/Precision": result["Precision"],
        f"{prefix}/Recall":    result["Recall"],
        f"{prefix}/F1":        result["F1"],
        f"{prefix}/ROC-AUC":   result["ROC-AUC"],
    })

    return result

results = []

# ============================================================
# 9. モデル 1: ベースライン - Logistic Regression
# ============================================================
print("\n" + "="*50)
print("モデル 1: Logistic Regression (ベースライン)")
print("="*50)

scaler = StandardScaler()
X_base_train_scaled = scaler.fit_transform(X_base_train)
X_base_test_scaled  = scaler.transform(X_base_test)

lr = LogisticRegression(random_state=SEED, max_iter=1000, class_weight="balanced")
lr.fit(X_base_train_scaled, y_train)

y_pred_lr   = lr.predict(X_base_test_scaled)
y_proba_lr  = lr.predict_proba(X_base_test_scaled)[:, 1]

result = evaluate_model("Logistic Regression (Baseline)", y_test, y_pred_lr, y_proba_lr)
results.append(result)

# ============================================================
# 10. モデル 2: Random Forest (ベースライン特徴量)
# ============================================================
print("\n" + "="*50)
print("モデル 2: Random Forest (ベースライン特徴量)")
print("="*50)

rf = RandomForestClassifier(
    n_estimators=100, random_state=SEED, class_weight="balanced", n_jobs=-1
)
rf.fit(X_base_train, y_train)

y_pred_rf   = rf.predict(X_base_test)
y_proba_rf  = rf.predict_proba(X_base_test)[:, 1]

result = evaluate_model("Random Forest (Baseline Features)", y_test, y_pred_rf, y_proba_rf)
results.append(result)

# ============================================================
# 11. モデル 3: LightGBM (拡張特徴量 + SMOTE)
# ============================================================
print("\n" + "="*50)
print("モデル 3: LightGBM (拡張特徴量 + SMOTE)")
print("="*50)

# SMOTE は Train データのみに適用（テストへのリーク防止）
smote = SMOTE(random_state=SEED)
X_ext_train_sm, y_train_sm = smote.fit_resample(X_ext_train, y_train)
print(f"SMOTE 後 Train: {len(X_ext_train_sm)}, Attrition率: {y_train_sm.mean():.2%}")

lgb_model = lgb.LGBMClassifier(
    n_estimators=50,     # エポック数は最大50まで
    learning_rate=0.05,
    num_leaves=31,
    random_state=SEED,
    class_weight="balanced",
    n_jobs=-1,
    verbose=-1
)
lgb_model.fit(
    X_ext_train_sm, y_train_sm,
    eval_set=[(X_ext_test, y_test)],
)

y_pred_lgb  = lgb_model.predict(X_ext_test)
y_proba_lgb = lgb_model.predict_proba(X_ext_test)[:, 1]

result = evaluate_model("LightGBM (Extended Features + SMOTE)", y_test, y_pred_lgb, y_proba_lgb)
results.append(result)

# ============================================================
# 12. モデル比較表
# ============================================================
df_results = pd.DataFrame(results)
print("\n" + "="*60)
print("【モデル比較サマリー】")
print("="*60)
print(df_results.to_string(index=False))

# ============================================================
# 13. 特徴量重要度（LightGBM）
# ============================================================
feat_imp = pd.DataFrame({
    "Feature":    extended_features,
    "Importance": lgb_model.feature_importances_
}).sort_values("Importance", ascending=False).head(15)

print("\n【LightGBM 特徴量重要度 TOP15】")
print(feat_imp.to_string(index=False))

# ============================================================
# 14. 可視化
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# --- (a) 特徴量重要度 ---
sns.barplot(data=feat_imp, y="Feature", x="Importance", ax=axes[0], palette="viridis")
axes[0].set_title("LightGBM Feature Importance (Top 15)")
axes[0].set_xlabel("Importance")

# --- (b) モデル比較 ---
metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
x = np.arange(len(metrics))
width = 0.25
for i, row in df_results.iterrows():
    axes[1].bar(x + i * width, [row[m] for m in metrics], width, label=row["Model"])
axes[1].set_xticks(x + width)
axes[1].set_xticklabels(metrics, rotation=15)
axes[1].set_ylim(0, 1.1)
axes[1].set_title("Model Comparison")
axes[1].set_ylabel("Score")
axes[1].legend(loc="lower right", fontsize=7)

plt.tight_layout()
plt.savefig("/home/ogasawara/educ_ml/gci/model_results.png", dpi=150, bbox_inches="tight")
print("\n可視化を保存: model_results.png")
wandb.log({"model_comparison": wandb.Image("/home/ogasawara/educ_ml/gci/model_results.png")})

# ============================================================
# 15. Confusion Matrix（最良モデル: LightGBM）
# ============================================================
cm = confusion_matrix(y_test, y_pred_lgb)
fig2, ax2 = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Stay", "Leave"], yticklabels=["Stay", "Leave"], ax=ax2)
ax2.set_title("LightGBM Confusion Matrix")
ax2.set_ylabel("True Label")
ax2.set_xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("/home/ogasawara/educ_ml/gci/confusion_matrix.png", dpi=150, bbox_inches="tight")
print("Confusion Matrixを保存: confusion_matrix.png")
wandb.log({"confusion_matrix": wandb.Image("/home/ogasawara/educ_ml/gci/confusion_matrix.png")})

# ============================================================
# 16. モデル評価指標の比較表を表示
# ============================================================
print("\n" + "=" * 70)
print("【モデル別 評価指標 比較表（テストセット）】")
print("=" * 70)

# 日本語ラベルで整形して表示
label_map = {
    "Accuracy":  "正確率  ",
    "Precision": "適合率  ",
    "Recall":    "再現率  ",
    "F1":        "F1スコア",
    "ROC-AUC":   "AUCスコア",
}

model_names = [r["Model"] for r in results]
short_names = ["ロジスティック回帰", "ランダムフォレスト ", "勾配ブースティング"]

# ヘッダー
header = f"{'指標':10s}" + "".join(f"{n:^22s}" for n in short_names)
print(header)
print("-" * 70)

# 各指標の行
for key, label in label_map.items():
    row = f"{label:10s}"
    values = [r[key] for r in results]
    best = max(values)
    for v in values:
        mark = " ★" if v == best else "  "
        row += f"{v:^20.4f}{mark}"
    print(row)

print("-" * 70)
print("★ = その指標で最高スコア")
print("=" * 70)

# wandb の run を終了
wandb.finish()
print("\nスクリプト完了。")
