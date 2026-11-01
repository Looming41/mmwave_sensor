"""
밴드 단계(Light/Deep/REM)에 최대한 맞도록 센서 기반 수면단계 모델을 보정한다 (후향/오프라인 분석용, 아침 리포트 방식).
  특징: 에폭(30초)별 재실/유효비율/거리 움직임/심박·호흡값 + 여러 길이의 앞뒤 문맥 롤링 + 밤 단위 정규화(+선택: 밤 경과 시간)
  모델: HistGradientBoosting + 로지스틱 회귀 앙상블
  보정: (1) 클래스 로짓 편향 보정(학습 밤의 구간 교차검증 예측으로 κ 최대화) (2) 밴드 수면 구조(전이 확률)를 학습한 Viterbi 평활화
  평가: 한 밤을 통째로 빼고(leave-one-night-out) 다른 밤에 적용. 라벨을 순환 이동시킨 우연 기준(귀무분포)과 비교.
주의: 2밤 1명. 밴드는 정답이 아니라 상용 제품 기준. 후향 분석(앞뒤 문맥, 밤 정규화)이라 실시간 판정에는 못 쓴다.

사용법: python3 scripts/fit_stage_to_band.py [--sessions M01_night1 M01_night2] [--time-prior]
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from analyze_night_vs_band import EPOCH, load  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
LAB = {"Light": 0, "Deep": 1, "REM": 2}
INV = np.array(["Light", "Deep", "REM"])


def epoch_table(session):
    mm, st, _ = load(session)
    t0 = max(st.t.iloc[0], mm.t_pc.iloc[0])
    t1 = min(st.t.iloc[-1], mm.t_pc.iloc[-1])
    edges = np.arange(t0, t1, EPOCH)
    t = mm.t_pc.values
    pres = mm.presence.fillna(0).values
    hr, rr, d = mm.heart_rate.values, mm.breath_rate.values, mm.distance_cm.values
    rows = []
    for e in edges:
        a, b = np.searchsorted(t, e), np.searchsorted(t, e + EPOCH)
        p, h, r, dd = pres[a:b], hr[a:b], rr[a:b], d[a:b]
        dv = dd[~np.isnan(dd)]
        hv, rv = h[(h > 0) & (p == 1)], r[(r > 0) & (p == 1)]
        rows.append({"pres": p.mean() if len(p) else 0, "hv": ((h > 0) & (p == 1)).mean() if len(p) else 0,
                     "bv": ((r > 0) & (p == 1)).mean() if len(p) else 0,
                     "dstd": dv.std() if len(dv) > 2 else np.nan, "drange": np.ptp(dv) if len(dv) > 2 else np.nan,
                     "njump": float((np.abs(np.diff(dv)) > 2).sum()) if len(dv) > 2 else 0.0,
                     "dmed": np.median(dv) if len(dv) else np.nan,
                     "hr": np.median(hv) if len(hv) >= 3 else np.nan, "rr": np.median(rv) if len(rv) >= 3 else np.nan})
    ep = pd.DataFrame(rows)
    ep["t"] = edges + EPOCH / 2
    k = np.searchsorted(st.t.values, ep.t.values).clip(0, len(st) - 1)
    ep["stage"] = st.stage.values[k]
    ep["min_since"] = (ep.t - ep.t.iloc[0]) / 60
    ep["frac"] = ep.min_since / ep.min_since.iloc[-1]
    return ep


def features(ep, time_prior):
    base = ep[["pres", "hv", "bv", "dstd", "drange", "njump", "dmed", "hr", "rr"]].copy()
    base["hr"] = base.hr.ffill().bfill()
    base["rr"] = base.rr.ffill().bfill()
    base = base.fillna(0)
    out = {c: base[c] for c in base}
    for w in (6, 10, 20, 40, 80):
        for c in ("pres", "hv", "bv", "dstd", "drange", "njump"):
            out[f"{c}_c{w}"] = base[c].rolling(w, min_periods=1, center=True).mean()
        for c in ("hr", "rr", "dmed"):
            out[f"{c}_sd{w}"] = base[c].rolling(w, min_periods=2, center=True).std().fillna(0)
            out[f"{c}_m{w}"] = base[c].rolling(w, min_periods=1, center=True).mean()
        out[f"njump_max{w}"] = base.njump.rolling(w, min_periods=1, center=True).max()
    F = pd.DataFrame(out)
    # 밤 단위 정규화(중앙값/IQR): 사람·설치·밤마다 다른 기준선 제거
    med, iqr = F.median(), (F.quantile(.75) - F.quantile(.25)).replace(0, 1)
    F = (F - med) / iqr
    if time_prior:
        F["min_since"] = ep.min_since.values / 60
        F["frac"] = ep.frac.values
    return F


def blocks(ep, hours=1):
    return ((ep.t - ep.t.iloc[0]) // (3600 * hours)).astype(int).values


def fit_models(Ftr, ytr):
    gbm = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=40,
                                         l2_regularization=1.0, random_state=0).fit(Ftr, ytr)
    sc = StandardScaler().fit(Ftr)
    lr = LogisticRegression(C=0.05, max_iter=2000).fit(sc.transform(Ftr), ytr)
    return {"gbm": gbm, "scaler": sc, "lr": lr}


def predict_models(m, F):
    return 0.5 * m["gbm"].predict_proba(F) + 0.5 * m["lr"].predict_proba(m["scaler"].transform(F))


def fit_predict(Ftr, ytr, Fte):
    return predict_models(fit_models(Ftr, ytr), Fte)


def oof_probs(F, y, blk, gap=20):
    P = np.full((len(y), 3), np.nan)
    for h in np.unique(blk):
        te = blk == h
        idx = np.where(te)[0]
        g = np.zeros(len(y), bool)
        g[max(0, idx.min() - gap):idx.max() + gap + 1] = True
        P[te] = fit_predict(F[~g], y[~g], F[te])
    return P


def tune_bias(P, y):
    b = np.zeros(3)
    L = np.log(P + 1e-9)
    best = cohen_kappa_score(y, (L + b).argmax(1))
    for _ in range(3):
        for j in (0, 1, 2):
            for v in np.linspace(-1.5, 1.5, 31):
                bb = b.copy()
                bb[j] = v
                k = cohen_kappa_score(y, (L + bb).argmax(1))
                if k > best + 1e-6:
                    best, b = k, bb
    return b


def trans_matrix(ys):
    T = np.ones((3, 3)) * 1.0  # 라플라스 평활
    for y in ys:
        for a, b in zip(y[:-1], y[1:]):
            T[a, b] += 1
    return T / T.sum(1, keepdims=True)


def viterbi(P, T, prior, w=1.0):
    L = w * (np.log(P + 1e-9) - np.log(prior + 1e-9))
    lt = np.log(T)
    n = len(P)
    dp = np.zeros((n, 3))
    bp = np.zeros((n, 3), int)
    dp[0] = L[0]
    for i in range(1, n):
        s = dp[i - 1][:, None] + lt
        bp[i] = s.argmax(0)
        dp[i] = s.max(0) + L[i]
    path = [dp[-1].argmax()]
    for i in range(n - 1, 0, -1):
        path.append(bp[i][path[-1]])
    return np.array(path[::-1])


def kappa_null(y, pred, rng, n=300, min_shift=60):
    ks = []
    for _ in range(n):
        s = rng.integers(min_shift, len(y) - min_shift)
        ks.append(cohen_kappa_score(np.roll(y, s), pred))
    return np.array(ks)


def kappa_ci(y, p, rng, blk=20, n=300):
    nb = len(y) // blk
    ks = []
    for _ in range(n):
        idx = np.concatenate([np.arange(b * blk, (b + 1) * blk) for b in rng.integers(0, nb, nb)])
        ks.append(cohen_kappa_score(y[idx], p[idx]))
    return np.percentile(ks, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", default=["M01_night1", "M01_night2"])
    ap.add_argument("--time-prior", action="store_true", help="밤 경과 시간 특징 포함(수면 구조 사전지식 사용)")
    a = ap.parse_args()
    data = {}
    for s in a.sessions:
        ep = epoch_table(s)
        ep = ep[ep.stage.isin(LAB)].reset_index(drop=True)
        data[s] = (ep, features(ep, a.time_prior), ep.stage.map(LAB).values)
        print(f"{s}: 에폭 {len(ep)}개, 분포 {dict(pd.Series(INV[data[s][2]]).value_counts())}")
    rng = np.random.default_rng(0)
    print(f"\n[설정] 특징 {data[a.sessions[0]][1].shape[1]}개, 밤 경과 시간 {'포함' if a.time_prior else '제외'}\n")
    allp = {"raw": [], "bias": [], "smooth": []}
    ally = []
    for te_s in a.sessions:
        tr_ss = [s for s in a.sessions if s != te_s]
        Ftr = pd.concat([data[s][1] for s in tr_ss], ignore_index=True)
        ytr = np.concatenate([data[s][2] for s in tr_ss])
        ep_te, Fte, yte = data[te_s]
        # 학습 밤들의 구간 교차검증 예측으로 편향 보정값 튜닝
        P_oof = np.concatenate([oof_probs(data[s][1], data[s][2], blocks(data[s][0])) for s in tr_ss])
        bias = tune_bias(P_oof, ytr)
        T = trans_matrix([data[s][2] for s in tr_ss])
        prior = np.bincount(ytr, minlength=3) / len(ytr)
        P = fit_predict(Ftr, ytr, Fte)
        L = np.log(P + 1e-9) + bias
        Pb = np.exp(L) / np.exp(L).sum(1, keepdims=True)
        p_raw, p_bias = P.argmax(1), Pb.argmax(1)
        p_sm = viterbi(Pb, T, prior)
        print(f"=== 학습: {tr_ss} -> 평가: {te_s} (재학습 없음) ===  편향 보정값 {np.round(bias, 2)} | 학습 밤 분포 {np.round(prior, 2)}")
        for name, p in (("기본 앙상블", p_raw), ("+ 클래스 편향 보정", p_bias), ("+ 편향 보정 + Viterbi 평활", p_sm)):
            k = cohen_kappa_score(yte, p)
            lo, hi = kappa_ci(yte, p, rng)
            null = kappa_null(yte, p, rng)
            pv = (np.sum(null >= k) + 1) / (len(null) + 1)
            print(f"  {name:<28} 정확도 {accuracy_score(yte, p):.3f} | κ {k:+.3f} (95% {lo:+.2f}~{hi:+.2f}) | 우연 기준 p={pv:.3f} | 예측 {dict(pd.Series(INV[p]).value_counts())}")
        print("  혼동행렬(행=밴드, 열=예측 Light/Deep/REM):", confusion_matrix(yte, p_sm, labels=[0, 1, 2]).tolist())
        allp["raw"].append(p_raw); allp["bias"].append(p_bias); allp["smooth"].append(p_sm); ally.append(yte)
    y = np.concatenate(ally)
    print("\n=== 두 방향 합산(전체 1,460여 에폭) ===")
    for k_, name in (("raw", "기본 앙상블"), ("bias", "+ 편향 보정"), ("smooth", "+ 편향 보정 + Viterbi 평활")):
        p = np.concatenate(allp[k_])
        print(f"  {name:<28} 정확도 {accuracy_score(y, p):.3f} | κ {cohen_kappa_score(y, p):+.3f}")

    # 최종: 모든 밤으로 학습한 보정 모델 저장 (성능은 위 교차 밤 수치만 신뢰)
    Fall = pd.concat([data[s][1] for s in a.sessions], ignore_index=True)
    yall = np.concatenate([data[s][2] for s in a.sessions])
    P_oof = np.concatenate([oof_probs(data[s][1], data[s][2], blocks(data[s][0])) for s in a.sessions])
    bias = tune_bias(P_oof, yall)
    joblib.dump({"models": fit_models(Fall, yall), "features": list(Fall.columns), "bias": bias, "trans": trans_matrix([data[s][2] for s in a.sessions]),
                 "prior": np.bincount(yall) / len(yall), "labels": list(INV), "time_prior": a.time_prior, "sessions": a.sessions,
                 "note": "후향(오프라인) 분석용. 교차 밤 성능만 신뢰."}, os.path.join(ROOT, "models", "sensor_stage_band_matched.joblib"))
    print(f"\n최종 보정 모델 저장: models/sensor_stage_band_matched.joblib (편향 {np.round(bias, 2)})")


if __name__ == "__main__":
    main()
