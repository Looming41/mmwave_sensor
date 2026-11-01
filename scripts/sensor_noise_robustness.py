"""
센서 오차가 수면단계 정확도에 미치는 영향 (시뮬레이션). 정답 없이 '이 센서 품질이면 어디까지 가능한가'를 추정한다.
  1) HF 수면 데이터셋 검증 밤(PSG 유래 심박·호흡, 30초 에폭)에 mmWave 오차를 입힌다.
     - 오차 풀: 60GHz 레이더 110명 공개 데이터에서 실제로 잰 (추정 - ECG 기준) 값. 누워 안정/앉아 안정 조건.
     - 또는 가우시안 오차(심박 sigma 스윕), 값 누락(dropout) 후 직전 값 유지.
  2) 데이터셋의 파생 특징 12개를 오차가 입혀진 값에서 다시 계산한다 (계산식은 원본과 일치함을 확인함:
     sdnn=rolling5 std, rmssd=sqrt(rolling4 mean diff^2), slope3=rolling3 mean diff, bfill).
  3) 기존 학습 모델(학습은 깨끗한 데이터로 했음, 재학습 없음)로 평가 -> 깨끗한 데이터 대비 하락폭.
한계: 오차를 에폭마다 독립 추출(실제는 연속 구간에서 오차가 이어질 수 있음), 레이더 오차 풀은 MR60BHA2가 아니라
      TI 60GHz 레이더 기준이며 심박은 기준선 알고리즘(M0) 오차, 학습은 깨끗한 데이터 기준(잡음 증강 안 함).

사용법: python3 scripts/sensor_noise_robustness.py [--nights 400]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import accuracy_score, cohen_kappa_score

sys.path.insert(0, os.path.dirname(__file__))
from evaluate_kappa_4class import FIVE_TO_FOUR, MAP2, MAP3, MAP4, MAP5, MODELS, predict  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
CACHE = os.path.join(ROOT, "data", "processed", "sleep_windows_cache")
WINDOW = 20


def make_feats(hr, rr, minutes):
    h, r = pd.Series(hr), pd.Series(rr)
    f = {
        "hr": h, "rr": r, "hr_mean": h,
        "hr_sdnn_5": h.rolling(5, min_periods=2).std().bfill(),
        "hr_rmssd_5": np.sqrt((h.diff() ** 2).rolling(4, min_periods=1).mean()).bfill(),
        "hr_slope_3": h.diff().rolling(3, min_periods=1).mean().bfill(),
        "rr_mean": r,
        "rr_sd_5": r.rolling(5, min_periods=2).std().bfill(),
        "rr_slope_3": r.diff().rolling(3, min_periods=1).mean().bfill(),
        "ratio": h / r, "product": h * r,
    }
    out = np.stack([f[k].to_numpy() for k in f] + [minutes], axis=1)
    return np.nan_to_num(out).astype(np.float32)


def error_pools(split="all"):
    """split: all | train(참가자 1~55) | test(56~110). 학습 증강과 평가가 같은 오차를 공유하지 않게 나눈다."""
    d = np.load(os.path.join(ROOT, "monitor", "radar60_hr_cache.npz"))
    S, ref, mag, sc, pid = d["S"], d["ref"], d["mag"], d["sc"], d["pid"]
    keep = np.ones(len(S), bool) if split == "all" else ((pid <= 55) if split == "train" else (pid > 55))
    S, ref, mag, sc = S[keep], ref[keep], mag[keep], sc[keep]
    from radar60_hr_improve import HR_GRID
    norm = S / (S.sum(-1, keepdims=True) + 1e-12)
    m0 = HR_GRID[np.argmax(norm[np.arange(len(S)), np.argmax(mag, axis=1)], axis=-1)]
    hr_err = m0 - ref
    br = pd.read_json(os.path.join(ROOT, "monitor", "radar60_baseline.json"))
    pn = br.pid.str[1:].astype(int)
    br = br[np.ones(len(br), bool) if split == "all" else ((pn <= 55) if split == "train" else (pn > 55))]
    pools = {}
    for s in ("Lying/Rest", "Sitting/Rest"):
        pools[s] = {"hr": hr_err[sc == s], "rr": (br[br.scenario == s].rr_est - br[br.scenario == s].rr_ref).to_numpy()}
    return pools


def corrupt(hr, rr, rng, hr_err=None, rr_err=None, hr_sigma=None, rr_sigma=None, dropout=0.0):
    h, r = hr.copy(), rr.copy()
    if hr_err is not None:
        h = h + rng.choice(hr_err, len(h))
    if hr_sigma:
        h = h + rng.normal(0, hr_sigma, len(h))
    if rr_err is not None:
        r = r + rng.choice(rr_err, len(r))
    if rr_sigma:
        r = r + rng.normal(0, rr_sigma, len(r))
    h, r = np.clip(h, 30, 200), np.clip(r, 4, 40)
    if dropout > 0:
        drop = rng.random(len(h)) < dropout
        h = pd.Series(np.where(drop, np.nan, h)).ffill().bfill().to_numpy()
        r = pd.Series(np.where(drop, np.nan, r)).ffill().bfill().to_numpy()
    return h, r


def metrics(preds, raw):
    y2 = np.array([MAP2[s] for s in raw]); y3 = np.array([MAP3[s] for s in raw])
    y4 = np.array([MAP4[s] for s in raw]); y5 = np.array([MAP5[s] for s in raw])
    p5 = preds["5"]; p4 = np.array([FIVE_TO_FOUR[v] for v in p5])
    out = {}
    for name, y, p in (("2c", y2, preds["2"]), ("3c", y3, preds["3"]), ("4c", y4, p4), ("5c", y5, p5)):
        out[name] = [round(float(accuracy_score(y, p)), 4), round(float(cohen_kappa_score(y, p)), 4)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nights", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", default="", help="모델 파일 접미사 (예: _noiseaug)")
    ap.add_argument("--pool-split", default="all", choices=["all", "train", "test"])
    ap.add_argument("--out", default="noise_robustness.json")
    args = ap.parse_args()

    df = load_dataset("abmallick/heart-breath-sleep-stage-dataset")["train"].to_pandas()
    df = df[(df.split == "val") & df.sleep_stage.isin([0, 1, 2, 3, 5])]
    ids = np.random.default_rng(args.seed).choice(df.night_id.unique(), args.nights, replace=False)
    nights = []
    for nid, g in df[df.night_id.isin(ids)].groupby("night_id"):
        g = g.sort_values("time_seconds")
        if len(g) >= WINDOW:
            nights.append((g.heart_rate.to_numpy(float), g.respiratory_rate.to_numpy(float),
                           g.minutes_since_start.to_numpy(float), g.sleep_stage.to_numpy(int), g))
    print(f"검증 밤 {len(nights)}개 사용", flush=True)
    ns = np.load(os.path.join(CACHE, "norm_stats.npz"))
    mean, std = ns["mean"], ns["std"]
    pools = error_pools(args.pool_split)
    for k, v in pools.items():
        print(f"오차 풀 {k}: 심박 n={len(v['hr'])} 평균|오차| {np.abs(v['hr']).mean():.1f} / 호흡 n={len(v['rr'])} 평균|오차| {np.abs(v['rr']).mean():.2f}")

    L, R = pools["Lying/Rest"], pools["Sitting/Rest"]
    scen = {
        "0 깨끗(재계산 대조)": {},
        "1 심박만 (누워 안정 오차)": dict(hr_err=L["hr"]),
        "2 호흡만 (누워 안정 오차)": dict(rr_err=L["rr"]),
        "3 둘 다 (누워 안정 오차)": dict(hr_err=L["hr"], rr_err=L["rr"]),
        "4 둘 다 (앉아 안정 오차)": dict(hr_err=R["hr"], rr_err=R["rr"]),
        "5 둘 다 + 누락10%": dict(hr_err=L["hr"], rr_err=L["rr"], dropout=0.10),
        "6 둘 다 + 누락30%": dict(hr_err=L["hr"], rr_err=L["rr"], dropout=0.30),
    }
    for s in (1, 2, 3, 5, 8):
        scen[f"7 심박 가우시안 sigma={s}"] = dict(hr_sigma=s)

    results = {}
    for name, kw in scen.items():
        t0 = time.time()
        rng = np.random.default_rng(1)
        Xs, raws = [], []
        for hr, rr, mins, stage, _ in nights:
            h, r = corrupt(hr, rr, rng, **kw)
            F = (make_feats(h, r, mins) - mean) / std
            Xs.append(sliding_window_view(F, WINDOW, axis=0).transpose(0, 2, 1))
            raws.append(stage[WINDOW - 1:])
        X = np.ascontiguousarray(np.concatenate(Xs).astype(np.float32)); raw = np.concatenate(raws)
        preds = {"2": predict(os.path.join(MODELS, f"sleep_bigru_2stage{args.suffix or '_full'}.pt"), 2, X),
                 "3": predict(os.path.join(MODELS, f"sleep_bigru_3stage{args.suffix or '_w0.5'}.pt"), 3, X),
                 "5": predict(os.path.join(MODELS, f"sleep_bigru_5stage{args.suffix or '_w0.5'}.pt"), 5, X)}
        results[name] = metrics(preds, raw)
        m = results[name]
        print(f"{name:<28} 4단계 {m['4c'][0]:.3f}/κ{m['4c'][1]:.3f} | 5단계 {m['5c'][0]:.3f}/κ{m['5c'][1]:.3f} | "
              f"3단계 {m['3c'][0]:.3f}/κ{m['3c'][1]:.3f} | 2단계 {m['2c'][0]:.3f}/κ{m['2c'][1]:.3f} ({time.time()-t0:.0f}초)", flush=True)
        del X
    json.dump(results, open(os.path.join(ROOT, "monitor", args.out), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
