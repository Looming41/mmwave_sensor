"""
센서 보정 파이프라인 (심박 보정 + 수면단계 센서 맞춤).
  1) 심박: 품질 게이트(거리 안정 & 고착 제외) 통과 에폭만 사용, 편향 보정(밴드 대비). 1시간 구간 교차검증으로 평가.
  2) 수면단계(Light/Deep/REM, 이 밤은 Wake가 거의 없음): 아래를 같은 교차검증으로 비교
       a 움직임 특징만(GBM)
       b 움직임 + 보정 심박/호흡 롤링 특징(GBM)
       c 기존 잡음 증강 BiGRU 그대로(보정 심박 입력)
       d BiGRU를 이 밤 데이터로 미세조정(구간 교차검증)
       e 스태킹: 움직임 + 보정 심박/호흡 롤링 + 기존 BiGRU 확률(GBM)
  교차검증: 1시간 구간을 통째로 빼고(앞뒤 10분 간격), 나머지로 학습/보정 -> 빼 둔 구간 평가.
  최종 산출물: 전체 데이터로 맞춘 보정값/모델 (monitor/sensor_calibration_<세션>.json, models/sensor_stage_gbm_<세션>.joblib)
주의: 한 사람 한 밤. 교차검증 수치만 믿을 것(전체 적합 모델의 성능은 낙관적). 밴드는 정답이 아니라 상용 제품 기준.

사용법: python3 scripts/calibrate_sleep_sensor.py [--session M01_night1]
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score

sys.path.insert(0, os.path.dirname(__file__))
from analyze_night_vs_band import kappa_ci, stage_windows  # noqa: E402
from calibrate_hr_gate import build  # noqa: E402
from evaluate_kappa_4class import BiGRUClassifier, MODELS  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
DEV = torch.device("cpu")
LAB = {"Light": 0, "Deep": 1, "REM": 2}
INV = np.array(["Light", "Deep", "REM"])
GAP = 20  # 에폭(10분)


def hr_gate(ep):
    return ep.hr.notna() & (ep.n_jump <= 3) & ~ep.stuck


def load_net(path):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    m = BiGRUClassifier(len(ck["features"]), 5).to(DEV)
    m.load_state_dict(ck["state_dict"])
    return m


def net_probs(m, X):
    m.eval()
    with torch.no_grad():
        p = torch.softmax(m(torch.from_numpy(X)), 1).numpy()
    return np.stack([p[:, 1] + p[:, 2], p[:, 3], p[:, 4]], 1)  # Light, Deep, REM


def finetune(path, Xtr, ytr, epochs=12, lr=3e-4, seed=0):
    torch.manual_seed(seed)
    m = load_net(path)
    idx = torch.tensor([2, 3, 4])  # N2(=Light), N3(=Deep), REM 출력 슬롯 재사용
    cnt = np.bincount(ytr, minlength=3).astype(np.float32)
    w = torch.tensor((len(ytr) / (3 * np.maximum(cnt, 1))) ** 0.5, dtype=torch.float32)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss(weight=w)
    X, y = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(y))
        for k in range(0, len(y), 64):
            b = perm[k:k + 64]
            opt.zero_grad()
            loss = crit(m(X[b])[:, idx], y[b])
            loss.backward()
            opt.step()
    return m


def ft_probs(m, X):
    m.eval()
    with torch.no_grad():
        return torch.softmax(m(torch.from_numpy(X))[:, [2, 3, 4]], 1).numpy()


def rolled(df, cols, wins=(10, 40)):
    out = {}
    for c in cols:
        s = df[c]
        for w in wins:
            out[f"{c}_m{w}"] = s.rolling(w, min_periods=1).mean()
            out[f"{c}_sd{w}"] = s.rolling(w, min_periods=2).std().fillna(0)
    return pd.DataFrame(out)


def stage_features(ep, bias):
    """에폭 표(build 결과) -> (움직임 특징, 움직임+심박/호흡 특징, 보정 심박 입력). 학습/검증에서 같은 계산을 쓰기 위한 공통 함수."""
    g = hr_gate(ep)
    hr_in = (ep.hr - bias).where(g).ffill().bfill().values
    mot = pd.DataFrame({"d_std": ep.d_std.fillna(0), "n_jump": ep.n_jump, "hr_valid": ep.hr_valid.fillna(0)})
    F_mot = pd.concat([mot, rolled(mot, ["d_std", "n_jump", "hr_valid"])], axis=1)
    vit = pd.DataFrame({"hr": pd.Series(hr_in), "rr": ep.rr.ffill().bfill()})
    F_mv = pd.concat([F_mot, vit, rolled(vit, ["hr", "rr"])], axis=1)
    F_mv["min_since"] = ep.min_since.values
    return F_mot.assign(min_since=ep.min_since.values), F_mv, hr_in


def score(name, y, p, rng, res):
    k = cohen_kappa_score(y, p)
    lo, hi = kappa_ci(y, p, rng)
    print(f"  {name:<40} 정확도 {accuracy_score(y, p):.3f} | κ {k:+.3f} (95% {lo:+.2f}~{hi:+.2f}) | 예측분포 {dict(pd.Series(INV[p]).value_counts())}")
    res[name] = {"acc": accuracy_score(y, p), "kappa": k, "ci": [lo, hi]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="M01_night1")
    a = ap.parse_args()
    ep = build(a.session)
    ep = ep[ep.stage.isin(LAB)].reset_index(drop=True)  # Wake 에폭은 이 밤에 거의 없어 제외
    n = len(ep)
    blk = ((ep.t - ep.t.iloc[0]) // 3600).astype(int).values
    print(f"에폭 {n}개 (Light/Deep/REM만), 1시간 구간 {len(np.unique(blk))}개")
    res = {}

    # ---------- 1) 심박 보정 ----------
    g = hr_gate(ep)
    d = (ep.hr - ep.band_hr)[g]
    print(f"\n[심박] 게이트 통과 {g.mean():.0%} / 전체 편향 {d.mean():+.1f} BPM")
    hr_cal_cv = np.full(n, np.nan)
    for h in np.unique(blk):
        te, tr = blk == h, (np.abs(blk - h) > 0) & g.values
        if tr.sum() > 20:
            hr_cal_cv[te] = ep.hr.values[te] - (ep.hr.values[tr] - ep.band_hr.values[tr]).mean()
    m = g.values & ~np.isnan(hr_cal_cv) & ep.band_hr.notna().values
    print(f"  보정 전 MAE {np.abs(ep.hr.values[m] - ep.band_hr.values[m]).mean():.1f} → 편향 보정 후(교차검증) MAE "
          f"{np.abs(hr_cal_cv[m] - ep.band_hr.values[m]).mean():.1f} | 상관(변하지 않음) {np.corrcoef(hr_cal_cv[m], ep.band_hr.values[m])[0, 1]:+.2f}")
    bias_all = float((ep.hr[g] - ep.band_hr[g]).mean())
    hr_cal_all = (ep.hr - bias_all).where(g)
    res["hr"] = {"gate": "거리 안정(n_jump<=3) & 고착 제외", "bias": bias_all, "coverage": float(g.mean())}

    # ---------- 2) 수면단계 ----------
    ns = np.load(os.path.join(ROOT, "data", "processed", "sleep_windows_cache", "norm_stats.npz"), allow_pickle=True)
    ns = {"mean": ns["mean"], "std": ns["std"]}
    y_all = ep.stage.map(LAB).values
    rng = np.random.default_rng(0)
    sl = slice(19, None)  # 윈도우 20개가 필요한 에폭부터 평가
    y = y_all[sl]
    print(f"\n[수면단계] 평가 에폭 {len(y)}개: {dict(pd.Series(INV[y]).value_counts())} | 가장 흔한 단계 정확도 {np.bincount(y).max() / len(y):.3f}")

    # 보정 심박(게이트 통과 값 - 편향, 통과 못 한 곳은 직전 값 유지) 입력과 특징 만들기
    F_mot, F_mv, hr_in = stage_features(ep, bias_all)
    X = stage_windows(ep, hr_in, ns)
    net = load_net(os.path.join(MODELS, "sleep_bigru_5stage_noiseaug.pt"))
    p_zero = net_probs(net, X)
    base = ep.copy()

    def cv_gbm(F, name):
        pred = np.full(n, -1)
        for h in np.unique(blk):
            te = blk == h
            idx = np.where(te)[0]
            gap = np.zeros(n, bool)
            gap[max(0, idx.min() - GAP):idx.max() + GAP + 1] = True
            tr = ~gap
            if len(np.unique(y_all[tr])) < 2:
                continue
            clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=0)
            pred[te] = clf.fit(F[tr], y_all[tr]).predict(F[te])
        ok = pred[sl] >= 0
        return pred[sl], ok

    def report(name, p, ok):
        score(name, y[ok], p[ok], rng, res)

    pz = p_zero.argmax(1)
    score("c 기존 BiGRU 그대로(보정 심박 입력)", y, pz, rng, res)
    p, ok = cv_gbm(F_mot, "a")
    report("a 움직임 특징만(GBM)", p, ok)
    p, ok = cv_gbm(F_mv, "b")
    report("b 움직임+보정 심박/호흡(GBM)", p, ok)

    # d) 미세조정 BiGRU (구간 교차검증), e) 스태킹
    pred_d = np.full(len(y), -1)
    stack = pd.DataFrame(np.zeros((n, 3)), columns=["p0", "p1", "p2"])
    P_ft = np.full((len(y), 3), np.nan)
    for h in np.unique(blk):
        te_e = blk == h
        idx_e = np.where(te_e)[0]
        gap = np.zeros(n, bool)
        gap[max(0, idx_e.min() - GAP):idx_e.max() + GAP + 1] = True
        tr_w = np.where(~gap[sl])[0]
        te_w = np.where(te_e[sl])[0]
        if len(te_w) == 0 or len(tr_w) < 100:
            continue
        m_ft = finetune(os.path.join(MODELS, "sleep_bigru_5stage_noiseaug.pt"), X[tr_w], y[tr_w])
        P_ft[te_w] = ft_probs(m_ft, X[te_w])
        pred_d[te_w] = P_ft[te_w].argmax(1)
    ok = pred_d >= 0
    report("d BiGRU 이 밤 미세조정(구간 교차검증)", pred_d, ok)

    stack_F = F_mv.copy()
    for j in range(3):
        stack_F[f"zs{j}"] = np.concatenate([np.full(19, np.nan), p_zero[:, j]])
    p, ok = cv_gbm(stack_F, "e")
    report("e 스태킹(움직임+심박/호흡+기존 BiGRU)", p, ok)

    # 최종 산출물: 전체 데이터로 맞춘 보정값/모델
    clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=0).fit(F_mv, y_all)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    joblib.dump({"model": clf, "features": list(F_mv.columns), "labels": list(INV), "note": "한 밤 한 사람 데이터로 맞춤. 교차검증 성능만 신뢰."},
                os.path.join(ROOT, "models", f"sensor_stage_gbm_{a.session}.joblib"))
    json.dump(res, open(os.path.join(ROOT, "monitor", f"sensor_calibration_{a.session}.json"), "w"), ensure_ascii=False, indent=1, default=float)
    print(f"\n저장: models/sensor_stage_gbm_{a.session}.joblib, monitor/sensor_calibration_{a.session}.json")


if __name__ == "__main__":
    main()
