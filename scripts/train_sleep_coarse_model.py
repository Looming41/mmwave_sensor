"""
HF heart-breath-sleep-stage-dataset로 "클래스를 줄이면" 정확도가 얼마나 오르는지
확인한다. 문헌에서 심박수/호흡수만으로 80% 가까이 나온다는 결과는 대부분
Wake/N1/N2/N3/REM 5분류가 아니라 더 단순한 분류(Wake vs Sleep, 또는
Wake/NREM/REM) 기준이라는 가설을 검증.

같은 데이터, 같은 피처, 같은 night-disjoint split으로 분류 단계만 바꿔가며 비교:
  5단계 (기존): Wake/N1/N2/N3/REM
  3단계        : Wake / NREM(N1+N2+N3) / REM
  2단계        : Wake / Sleep(N1+N2+N3+REM)
"""
import os

from datasets import load_dataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

FEATURES = [
    "heart_rate", "respiratory_rate",
    "hr_mean", "hr_sdnn_5", "hr_rmssd_5", "hr_slope_3",
    "rr_mean", "rr_sd_5", "rr_slope_3",
    "hr_rr_ratio", "hr_rr_product",
]

STAGE5 = {0: "Wake", 1: "N1", 2: "N2", 3: "N3", 5: "REM"}
STAGE3 = {0: "Wake", 1: "NREM", 2: "NREM", 3: "NREM", 5: "REM"}
STAGE2 = {0: "Wake", 1: "Sleep", 2: "Sleep", 3: "Sleep", 5: "Sleep"}


def evaluate(df, mapping, name):
    df = df.copy()
    df["target"] = df["sleep_stage"].map(mapping)

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    clf.fit(train_df[FEATURES], train_df["target"])
    pred = clf.predict(val_df[FEATURES])

    acc = accuracy_score(val_df["target"], pred)
    f1 = f1_score(val_df["target"], pred, average="macro")

    print(f"\n{'='*50}\n{name}\n{'='*50}")
    print(f"정확도: {acc:.3f} | macro F1: {f1:.3f}")
    print(classification_report(val_df["target"], pred, digits=3))
    return acc, f1


def main():
    ds = load_dataset("abmallick/heart-breath-sleep-stage-dataset")["train"]
    df = ds.to_pandas()
    df = df[df["sleep_stage"].isin(STAGE5.keys())]

    r5 = evaluate(df, STAGE5, "5단계 (Wake/N1/N2/N3/REM) — 기존")
    r3 = evaluate(df, STAGE3, "3단계 (Wake/NREM/REM)")
    r2 = evaluate(df, STAGE2, "2단계 (Wake/Sleep)")

    print(f"\n{'='*50}\n정확도 비교: 5단계 {r5[0]:.3f} | 3단계 {r3[0]:.3f} | 2단계 {r2[0]:.3f}")


if __name__ == "__main__":
    main()
