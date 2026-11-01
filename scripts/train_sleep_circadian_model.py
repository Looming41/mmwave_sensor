"""
Walch et al. 논문 제안: "서캐디언(시계시간/경과시간) 피처가 심박수보다
수면단계 예측에 더 크게 기여한다" — HF 데이터셋에 있는 minutes_since_start를
추가해서 실제로 오르는지 확인.

mmWave 배포 시에도 공짜로 쓸 수 있는 피처다(센서 추가 없이 그냥 현재 시각/
모니터링 시작 후 경과시간을 쓰면 됨).
"""
import os

from datasets import load_dataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

BASE_FEATURES = [
    "heart_rate", "respiratory_rate",
    "hr_mean", "hr_sdnn_5", "hr_rmssd_5", "hr_slope_3",
    "rr_mean", "rr_sd_5", "rr_slope_3",
    "hr_rr_ratio", "hr_rr_product",
]
CIRCADIAN_FEATURES = BASE_FEATURES + ["minutes_since_start"]
MAP2 = {0: "Wake", 1: "Sleep", 2: "Sleep", 3: "Sleep", 5: "Sleep"}


def run(df, feats, name):
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf.fit(train_df[feats], train_df["target"])
    pred = clf.predict(val_df[feats])
    acc = accuracy_score(val_df["target"], pred)
    f1 = f1_score(val_df["target"], pred, average="macro")
    print(f"\n{'='*50}\n{name}\n{'='*50}")
    print(f"정확도: {acc:.3f} | macro F1: {f1:.3f}")
    print(classification_report(val_df["target"], pred, digits=3))

    print("피처 중요도:")
    for n, imp in sorted(zip(feats, clf.feature_importances_), key=lambda x: -x[1])[:6]:
        marker = " <- 경과시간" if n == "minutes_since_start" else ""
        print(f"  {n}: {imp:.3f}{marker}")
    return acc, f1


def main():
    ds = load_dataset("abmallick/heart-breath-sleep-stage-dataset")["train"]
    df = ds.to_pandas()
    df = df[df["sleep_stage"].isin(MAP2.keys())]
    df["target"] = df["sleep_stage"].map(MAP2)

    r1 = run(df, BASE_FEATURES, "기존 (심박+호흡 피처만)")
    r2 = run(df, CIRCADIAN_FEATURES, "경과시간 추가")

    print(f"\n정확도: 기존 {r1[0]:.3f} -> 경과시간 추가 {r2[0]:.3f}")
    print(f"F1:   기존 {r1[1]:.3f} -> 경과시간 추가 {r2[1]:.3f}")


if __name__ == "__main__":
    main()
