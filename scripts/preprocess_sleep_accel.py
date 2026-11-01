"""
PhysioNet sleep-accel(Walch et al., Apple Watch 심박수 + 진짜 PSG 수면단계 라벨)을
30초 에폭 단위 피처 테이블로 변환한다.

호흡수는 없음(심박수만) — HF 데이터셋보다 더 제한된 조건에서 얼마나 되는지 확인.
라벨: 0=Wake,1=N1,2=N2,3=N3,4=N4(구식 표기, N3로 합침),5=REM,-1=미채점(제외)

사용법:
  python3 scripts/preprocess_sleep_accel.py
  -> data/processed/sleep_accel_epochs.csv
"""
import glob
import os

import numpy as np
import pandas as pd

DATA_DIR = os.path.expanduser("~/다운로드/sleep-accel")
OUT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "processed", "sleep_accel_epochs.csv"
)
EPOCH = 30.0
STAGE_MAP = {0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "N3", 5: "REM"}


def process_subject(subject_id):
    hr = pd.read_csv(
        os.path.join(DATA_DIR, "heart_rate", f"{subject_id}_heartrate.txt"),
        header=None, names=["t", "hr"],
    )
    labels = pd.read_csv(
        os.path.join(DATA_DIR, "labels", f"{subject_id}_labeled_sleep.txt"),
        header=None, sep=" ", names=["t", "code"],
    )
    labels = labels[labels["code"].isin(STAGE_MAP.keys())]

    rows = []
    for _, lrow in labels.iterrows():
        lo, hi = lrow["t"], lrow["t"] + EPOCH
        seg = hr[(hr["t"] >= lo) & (hr["t"] < hi)]["hr"].values
        if len(seg) < 1:
            continue
        rows.append({
            "subject": subject_id,
            "t": lrow["t"],
            "hr_mean": float(seg.mean()),
            "hr_min": float(seg.min()),
            "hr_max": float(seg.max()),
            "hr_std": float(seg.std()) if len(seg) > 1 else 0.0,
            "n_samples": len(seg),
            "stage": STAGE_MAP[lrow["code"]],
        })
    return rows


def main():
    subjects = sorted(
        os.path.basename(p).replace("_heartrate.txt", "")
        for p in glob.glob(os.path.join(DATA_DIR, "heart_rate", "*_heartrate.txt"))
    )
    print(f"대상자 {len(subjects)}명 처리 중...")

    all_rows = []
    for s in subjects:
        all_rows.extend(process_subject(s))

    df = pd.DataFrame(all_rows)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df.to_csv(OUT_PATH, index=False)

    print(f"총 {len(df)}에폭, 대상자 {df['subject'].nunique()}명 -> {OUT_PATH}")
    print(df["stage"].value_counts())


if __name__ == "__main__":
    main()
