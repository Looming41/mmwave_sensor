"""
HF(1,063만행, PPG) + sleep-accel(31명, 애플워치, 진짜 PSG)을 "둘 다 가진
심박수 피처(hr_mean, hr_sdnn_5)"만으로 합쳐서 표본을 늘려본다.

주의: Apnea-ECG+APSAA를 합쳤을 때 서로 다른 측정방식 때문에 오히려 저하됐던
전례가 있다 — 여기서도 같은 위험(PPG 센서 종류, 모집단 차이)이 있을 수 있음.
합친 모델이 HF 단독(Wake/Sleep 73.0%)보다 나은지가 핵심 질문.
"""
import os

import pandas as pd
from datasets import load_dataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit

ACCEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "processed", "sleep_accel_epochs.csv"
)
COMMON = ["hr_mean", "hr_sdnn_5"]
MAP2_HF = {0: "Wake", 1: "Sleep", 2: "Sleep", 3: "Sleep", 5: "Sleep"}
MAP2_ACC = {"Wake": "Wake", "N1": "Sleep", "N2": "Sleep", "N3": "Sleep", "REM": "Sleep"}


def load_hf():
    ds = load_dataset("abmallick/heart-breath-sleep-stage-dataset")["train"]
    df = ds.to_pandas()
    df = df[df["sleep_stage"].isin(MAP2_HF.keys())]
    df["target"] = df["sleep_stage"].map(MAP2_HF)
    df["group"] = "hf_" + df["night_id"].astype(str)
    df["source"] = "hf"
    return df[["group", "source", "target"] + COMMON]


def load_accel():
    df = pd.read_csv(ACCEL_PATH)
    df = df.sort_values(["subject", "t"])
    df["hr_sdnn_5"] = (
        df.groupby("subject")["hr_mean"]
        .transform(lambda s: s.rolling(10, min_periods=2).std())
        .fillna(0)
    )
    df["target"] = df["stage"].map(MAP2_ACC)
    df["group"] = "acc_" + df["subject"].astype(str)
    df["source"] = "accel"
    return df[["group", "source", "target"] + COMMON]


def evaluate(df, name):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr, te = next(splitter.split(df, groups=df["group"]))
    train_df, test_df = df.iloc[tr], df.iloc[te]

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf.fit(train_df[COMMON], train_df["target"])
    pred = clf.predict(test_df[COMMON])

    acc = accuracy_score(test_df["target"], pred)
    f1 = f1_score(test_df["target"], pred, average="macro")
    print(f"\n{'='*55}\n{name} (train {train_df['group'].nunique()}그룹 / test {test_df['group'].nunique()}그룹, {len(df)}에폭)\n{'='*55}")
    print(f"정확도: {acc:.3f} | macro F1: {f1:.3f}")
    print(classification_report(test_df["target"], pred, digits=3))
    return acc, f1


def main():
    hf = load_hf()
    accel = load_accel()
    combined = pd.concat([hf, accel], ignore_index=True)

    r1 = evaluate(hf, "1) HF 단독 (공통피처만 재확인)")
    r2 = evaluate(accel, "2) sleep-accel 단독 (공통피처만 재확인)")
    r3 = evaluate(combined, "3) 합친 데이터")

    print(f"\n정확도 비교: HF {r1[0]:.3f} | accel {r2[0]:.3f} | 합친 모델 {r3[0]:.3f}")
    print(f"F1 비교:   HF {r1[1]:.3f} | accel {r2[1]:.3f} | 합친 모델 {r3[1]:.3f}")


if __name__ == "__main__":
    main()
