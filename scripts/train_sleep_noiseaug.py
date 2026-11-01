"""
mmWave 오차를 입힌 수면 데이터로 BiGRU를 재학습한다 (잡음 증강).
  - 학습 밤마다 심박·호흡 원값에 센서 오차를 입히고 파생 특징 12개를 다시 계산해 윈도우(20에폭)를 만든다.
  - 오차 구성(밤마다 무작위): 25% 깨끗 / 30% 레이더 실측 오차(누워 안정) / 15% 레이더 실측 오차(앉아 안정) /
    15% 가우시안(심박 0.5~5 BPM, 호흡 0~2) / 15% 누워 안정 오차 + 값 누락 5~30%
  - 오차 풀은 레이더 참가자 1~55번만 사용 (평가는 56~110번 풀로 해서 같은 오차를 공유하지 않는다)
  - 모델/하이퍼파라미터는 기존과 동일(BiGRU h64, 클래스 가중치 power 0.5). 저장: models/sleep_bigru_{2,3,5}stage_noiseaug.pt
평가: python3 scripts/sensor_noise_robustness.py --suffix _noiseaug --pool-split test --out noise_robustness_aug.json

사용법: python3 scripts/train_sleep_noiseaug.py [--epochs 6] [--tags 5stage 3stage 2stage]
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, os.path.dirname(__file__))
from evaluate_kappa_4class import BiGRUClassifier, MAP2, MAP3, MAP5  # noqa: E402
from sensor_noise_robustness import CACHE, WINDOW, corrupt, error_pools, make_feats  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
device = torch.device("xpu" if torch.xpu.is_available() else "cpu")
_G = {}


def noise_config(rng, pools):
    L, R = pools["Lying/Rest"], pools["Sitting/Rest"]
    r = rng.random()
    if r < 0.25:
        return {}
    if r < 0.55:
        return dict(hr_err=L["hr"], rr_err=L["rr"])
    if r < 0.70:
        return dict(hr_err=R["hr"], rr_err=R["rr"])
    if r < 0.85:
        return dict(hr_sigma=rng.uniform(0.5, 5), rr_sigma=rng.uniform(0, 2))
    return dict(hr_err=L["hr"], rr_err=L["rr"], dropout=rng.uniform(0.05, 0.3))


def build_night(args):
    i, hr, rr, mins, stage, seed = args
    rng = np.random.default_rng(seed)
    h, r = corrupt(hr, rr, rng, **noise_config(rng, _G["pools"]))
    F = (make_feats(h, r, mins) - _G["mean"]) / _G["std"]
    return sliding_window_view(F, WINDOW, axis=0).transpose(0, 2, 1).astype(np.float32), stage[WINDOW - 1:].astype(np.int8)


def build_train(pools, mean, std, workers):
    df = load_dataset("abmallick/heart-breath-sleep-stage-dataset")["train"].to_pandas()
    df = df[(df.split == "train") & df.sleep_stage.isin([0, 1, 2, 3, 5])]
    jobs = []
    for i, (nid, g) in enumerate(df.groupby("night_id")):
        g = g.sort_values("time_seconds")
        if len(g) >= WINDOW:
            jobs.append((i, g.heart_rate.to_numpy(float), g.respiratory_rate.to_numpy(float),
                         g.minutes_since_start.to_numpy(float), g.sleep_stage.to_numpy(int), 1000 + i))
    del df
    print(f"학습 밤 {len(jobs)}개 윈도우 생성 시작", flush=True)
    _G.update(pools=pools, mean=mean, std=std)
    t0 = time.time()
    Xs, ys = [], []
    with Pool(workers) as p:
        for k, (X, y) in enumerate(p.imap(build_night, jobs, chunksize=32)):
            Xs.append(X); ys.append(y)
            if k % 1000 == 0:
                print(f"  {k}/{len(jobs)}밤 ({time.time() - t0:.0f}초)", flush=True)
    X = np.concatenate(Xs); y = np.concatenate(ys).astype(np.int64)
    del Xs, ys
    print(f"윈도우 {len(X):,}개 ({time.time() - t0:.0f}초, {X.nbytes / 1e9:.1f}GB)", flush=True)
    return X, y


def train(tag, X, raw, mapping, n_classes, names, epochs, norm, power=0.5, batch=2048):
    y = np.array([mapping[s] for s in raw], dtype=np.int64)
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    w = torch.tensor((len(y) / (n_classes * np.maximum(counts, 1))) ** power, dtype=torch.float32).to(device)
    print(f"[{tag}] 클래스 가중치: {dict(zip(names, w.cpu().numpy().round(2)))}", flush=True)
    model = BiGRUClassifier(X.shape[2], n_classes).to(device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    n = len(y)
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for k in range(0, n, batch):
            idx = perm[k:k + batch]
            xb, yb = Xt[idx].to(device), yt[idx].to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            if (k // batch) % 500 == 0:
                print(f"    [{tag} ep{ep + 1}] {k / n * 100:5.1f}% loss {loss.item():.4f} ({time.time() - t0:.0f}초)", flush=True)
        sched.step()
        print(f"[{tag} epoch {ep + 1}/{epochs}] loss={tot / n:.4f} ({time.time() - t0:.0f}초)", flush=True)
    torch.save({"state_dict": model.state_dict(), "mean": norm["mean"], "std": norm["std"],
                "features": list(norm["features"]), "window": int(norm["window"]), "names": names},
               os.path.join(ROOT, "models", f"sleep_bigru_{tag}_noiseaug.pt"))
    print(f"[{tag}] 저장 완료", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--tags", nargs="+", default=["5stage", "3stage", "2stage"])
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    print(f"디바이스: {device}", flush=True)
    norm = np.load(os.path.join(CACHE, "norm_stats.npz"), allow_pickle=True)
    pools = error_pools("train")
    X, raw = build_train(pools, norm["mean"], norm["std"], args.workers)
    spec = {"5stage": (MAP5, 5, ["Wake", "N1", "N2", "N3", "REM"]),
            "3stage": (MAP3, 3, ["Wake", "NREM", "REM"]),
            "2stage": (MAP2, 2, ["Wake", "Sleep"])}
    for tag in args.tags:
        m, n, names = spec[tag]
        train(tag, X, raw, m, n, names, args.epochs, norm)
    print("전체 완료", flush=True)


if __name__ == "__main__":
    main()
