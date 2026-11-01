"""
PhysioNet sleep-accel(진짜 PSG 라벨, 31명, 심박수만)로 수면단계 분류.
사람(subject) 단위로 train/test 분리. 5/3/2단계 비교.
"""
import os

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "processed", "sleep_accel_epochs.csv"
)
FEATURES = ["hr_mean", "hr_min", "hr_max", "hr_std", "n_samples"]

MAP3 = {"Wake": "Wake", "N1": "NREM", "N2": "NREM", "N3": "NREM", "REM": "REM"}
MAP2 = {"Wake": "Wake", "N1": "Sleep", "N2": "Sleep", "N3": "Sleep", "REM": "Sleep"}


def add_rolling(df):
    df = df.sort_values(["subject", "t"]).copy()
    g = df.groupby("subject")["hr_mean"]
    df["hr_mean_roll_mean_5"] = g.transform(lambda s: s.rolling(5, min_periods=1).mean())
    df["hr_mean_roll_std_5"] = g.transform(lambda s: s.rolling(5, min_periods=2).std()).fillna(0)
    return df


def evaluate(df, target_col, name, train_idx, test_idx, feats):
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf.fit(train_df[feats], train_df[target_col])
    pred = clf.predict(test_df[feats])
    acc = accuracy_score(test_df[target_col], pred)
    f1 = f1_score(test_df[target_col], pred, average="macro")
    print(f"\n{'='*50}\n{name}\n{'='*50}")
    print(f"정확도: {acc:.3f} | macro F1: {f1:.3f}")
    print(classification_report(test_df[target_col], pred, digits=3))
    return acc, f1


def main():
    df = pd.read_csv(DATA_PATH)
    df = add_rolling(df)
    feats = FEATURES + ["hr_mean_roll_mean_5", "hr_mean_roll_std_5"]

    df["stage3"] = df["stage"].map(MAP3)
    df["stage2"] = df["stage"].map(MAP2)

    print(f"전체 {len(df)}에폭, 대상자 {df['subject'].nunique()}명")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(df, groups=df["subject"]))
    print(f"Train {df.iloc[train_idx]['subject'].nunique()}명 / Test {df.iloc[test_idx]['subject'].nunique()}명")

    r5 = evaluate(df, "stage", "5단계 (심박수만, sleep-accel)", train_idx, test_idx, feats)
    r3 = evaluate(df, "stage3", "3단계 (Wake/NREM/REM)", train_idx, test_idx, feats)
    r2 = evaluate(df, "stage2", "2단계 (Wake/Sleep)", train_idx, test_idx, feats)

    print(f"\n정확도 비교: 5단계 {r5[0]:.3f} | 3단계 {r3[0]:.3f} | 2단계 {r2[0]:.3f}")


if __name__ == "__main__":
    main()
