"""
HF 수면데이터셋의 train/val 윈도우(피처 시계열)를 한 번 만들어서 디스크에
저장해둔다. 지금까지 실험마다(circadian 테스트, 5/3/2단계, 전체데이터 재학습)
매번 처음부터 다시 만드느라 시간을 반복 소모했음 — 이후 실험(클래스가중치
조정, 윈도우 길이 변경 등)은 이 캐시를 불러오기만 하면 되므로 훨씬 빨라진다.

night_id도 같이 저장해서 밤 단위 스무딩/분석에 쓸 수 있게 한다.
"""
import os
import time

import numpy as np
from datasets import load_dataset

FEATURES = [
    "heart_rate", "respiratory_rate",
    "hr_mean", "hr_sdnn_5", "hr_rmssd_5", "hr_slope_3",
    "rr_mean", "rr_sd_5", "rr_slope_3",
    "hr_rr_ratio", "hr_rr_product",
    "minutes_since_start",
]
WINDOW = 20
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "sleep_windows_cache")


def build_windows(df, mean=None, std=None):
    X, raw_stage, night_ids = [], [], []
    t0 = time.time()
    for i, (nid, g) in enumerate(df.groupby("night_id")):
        g = g.sort_values("time_seconds")
        feats = g[FEATURES].values.astype(np.float32)
        stages = g["sleep_stage"].values.astype(np.int64)
        if len(feats) < WINDOW:
            continue
        for end in range(WINDOW - 1, len(feats)):
            X.append(feats[end - WINDOW + 1: end + 1])
            raw_stage.append(stages[end])
            night_ids.append(nid)
        if i % 1000 == 0:
            print(f"  {i}밤째... ({time.time()-t0:.0f}초)", flush=True)
    X = np.stack(X)
    raw_stage = np.array(raw_stage)
    night_ids = np.array(night_ids)
    if mean is None:
        mean, std = X.mean(axis=(0, 1)), X.std(axis=(0, 1)) + 1e-6
    X = ((X - mean) / std).astype(np.float32)
    print(f"윈도우 {len(X)}개 완료 ({time.time()-t0:.0f}초)", flush=True)
    return X, raw_stage, night_ids, mean, std


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ds = load_dataset("abmallick/heart-breath-sleep-stage-dataset")["train"]
    df = ds.to_pandas()
    df = df[df["sleep_stage"].isin({0, 1, 2, 3, 5})]

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]
    print(f"Train {train_df['night_id'].nunique()}밤 / Val {val_df['night_id'].nunique()}밤 / Test {test_df['night_id'].nunique()}밤", flush=True)

    print("\n[Train]", flush=True)
    X_tr, raw_tr, night_tr, mean, std = build_windows(train_df)
    np.savez(os.path.join(OUT_DIR, "train.npz"), X=X_tr, raw_stage=raw_tr, night_id=night_tr)
    del X_tr
    print("train.npz 저장 완료", flush=True)

    print("\n[Val]", flush=True)
    X_va, raw_va, night_va, _, _ = build_windows(val_df, mean=mean, std=std)
    np.savez(os.path.join(OUT_DIR, "val.npz"), X=X_va, raw_stage=raw_va, night_id=night_va)
    del X_va
    print("val.npz 저장 완료", flush=True)

    print("\n[Test]", flush=True)
    X_te, raw_te, night_te, _, _ = build_windows(test_df, mean=mean, std=std)
    np.savez(os.path.join(OUT_DIR, "test.npz"), X=X_te, raw_stage=raw_te, night_id=night_te)
    print("test.npz 저장 완료", flush=True)

    np.savez(os.path.join(OUT_DIR, "norm_stats.npz"), mean=mean, std=std, features=np.array(FEATURES), window=WINDOW)
    print(f"\n정규화 통계 저장 완료. 캐시 위치: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
