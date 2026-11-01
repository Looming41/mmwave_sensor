"""
Wake/Sleep 2분류 + 경과시간(minutes_since_start) 피처를 넣은 최종 버전을
저장한다 (train_sleep_circadian_model.py의 결과를 .joblib으로 남김).
정확도 78.8%, macro F1 0.755 (검증셋 기준).
"""
import os

import joblib
from datasets import load_dataset
from sklearn.ensemble import RandomForestClassifier

FEATURES = [
    "heart_rate", "respiratory_rate",
    "hr_mean", "hr_sdnn_5", "hr_rmssd_5", "hr_slope_3",
    "rr_mean", "rr_sd_5", "rr_slope_3",
    "hr_rr_ratio", "hr_rr_product",
    "minutes_since_start",
]
MAP2 = {0: "Wake", 1: "Sleep", 2: "Sleep", 3: "Sleep", 5: "Sleep"}
MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "models", "sleep_binary_circadian_classifier.joblib"
)


def main():
    ds = load_dataset("abmallick/heart-breath-sleep-stage-dataset")["train"]
    df = ds.to_pandas()
    df = df[df["sleep_stage"].isin(MAP2.keys())]
    df["target"] = df["sleep_stage"].map(MAP2)

    train_df = df[df["split"] == "train"]

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf.fit(train_df[FEATURES], train_df["target"])

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({"model": clf, "features": FEATURES}, MODEL_PATH)
    print(f"저장: {MODEL_PATH}")
    print("피처:", FEATURES)


if __name__ == "__main__":
    main()
