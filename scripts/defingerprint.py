"""
밤 지문 지우기 실험. 특징은 이미 밤별 순위 정규화라 값 수준 차이는 없고, 지문은 특징 간 상관 구조에 남아 있음.
변환(정답 없이 그 밤 센서값만 사용 -> 새 밤에도 그대로 적용 가능):
  raw    기존(밤별 순위)
  coral  밤별 공분산을 학습 밤 평균 공분산으로 맞춤(밤 안 화이트닝 후 기준 공분산으로 재색칠)
  pca_k  학습 밤 공통 PCA 상위 k축으로 투영 후 밤별 순위 재정규화(밤 고유 잔여 축 버림)
평가: (1) 지문 = 특징으로 몇 일차 밤인지 맞히는 정확도(낮을수록 지문 적음)
      (2) 16밤 한 밤 빼기 κ/정확도: v1식 로지스틱, 규제 부스팅, +워치 점수 순위평균
실행: python3 scripts/defingerprint.py
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, cohen_kappa_score  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import eval_radar_wifi_fusion as FU  # noqa: E402
import stage_calib_v4 as V  # noqa: E402
import transfer_watch as TW  # noqa: E402

N = V.NIGHTS


def msqrt(C, inv=False):
    w, U = np.linalg.eigh(C)
    w = np.clip(w, 1e-6, None)
    return (U * (w ** (-0.5 if inv else 0.5))) @ U.T


def coral(Xs, ref_cov, lam=0.05):
    out = {}
    for s, X in Xs.items():
        mu = X.mean(0)
        C = np.cov(X - mu, rowvar=False) + lam * np.eye(X.shape[1])
        out[s] = (X - mu) @ msqrt(C, inv=True) @ msqrt(ref_cov) + mu
    return out


def rankcols(Z):
    return np.column_stack([FU.rank(Z[:, j]) for j in range(Z.shape[1])])


def transform(kind, R, tr):
    if kind == "raw":
        return R
    if kind == "coral":
        ref = np.mean([np.cov(R[s], rowvar=False) for s in tr], 0) + 0.05 * np.eye(R[tr[0]].shape[1])
        return coral(R, ref)
    k = int(kind.split("_")[1])
    p = PCA(k, random_state=0).fit(np.vstack([R[s] for s in tr]))
    return {s: rankcols(p.transform(R[s])) for s in R}


def fingerprint(Z, sub=0.25):
    rng = np.random.default_rng(0)
    X = np.vstack([Z[s] for s in N])
    g = np.concatenate([[i] * len(Z[s]) for i, s in enumerate(N)])
    idx = rng.permutation(len(g))[:int(len(g) * sub)]
    a, b = idx[:len(idx) // 2], idx[len(idx) // 2:]
    m = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=0).fit(X[a], g[a])
    return accuracy_score(g[b], m.predict(X[b]))


def main():
    D = V.load()
    raw = TW.radar_raw()
    W = TW.walch_nights()
    cols = [c for c in W[0][1].columns if not c.startswith("h_")]
    emd, emr = TW.fit_ext(W, cols)
    E = {s: (FU.rank(emd.predict_proba(TW.feats(*raw[s])[cols])[:, 1]),
             FU.rank(V.smooth(emr.predict_proba(TW.feats(*raw[s])[cols])[:, 1], 20))) for s in N}
    R = {s: V.X(D, s, ["B", "P"]).fillna(0.5).values for s in N}
    kinds = ["raw", "coral", "pca_10", "pca_25"]
    for k in kinds:
        print(f"지문({k}): 몇 일차 밤인지 맞히기 {fingerprint(transform(k, R, N)):.0%} (찍기 6%)", flush=True)
    models = ["lr", "gbm", "lr+watch", "gbm+watch"]
    res = {(k, m): ([], []) for k in kinds for m in models}
    for te in N:
        tr = [s for s in N if s != te]
        y = D[te]["y"]
        mk = ~np.isnan(y)
        line = f"{te:<12}"
        for k in kinds:
            Z = transform(k, R, tr)
            ok = {s: ~np.isnan(D[s]["y"]) for s in tr}
            nd = {s: ok[s] & (D[s]["y"] != 1) for s in tr}
            Xd = np.vstack([Z[s][ok[s]] for s in tr])
            yd = np.concatenate([D[s]["y"][ok[s]] == 1 for s in tr])
            Xr = np.vstack([Z[s][nd[s]] for s in tr])
            yr = np.concatenate([D[s]["y"][nd[s]] == 2 for s in tr])
            sc = {}
            for m, mkf in (("lr", lambda c: LogisticRegression(C=c, max_iter=5000)),
                           ("gbm", lambda c: V.gbm(True))):
                pdp = mkf(1e-4 if k == "raw" else 1e-3).fit(Xd, yd).predict_proba(Z[te])[:, 1]
                prm = mkf(1e-2).fit(Xr, yr).predict_proba(Z[te])[:, 1]
                sc[m] = (FU.rank(pdp), FU.rank(V.smooth(prm, 20)))
                sc[m + "+watch"] = ((sc[m][0] + E[te][0]) / 2, (sc[m][1] + E[te][1]) / 2)
            for m in models:
                p = FU.assign(*sc[m])
                res[(k, m)][0].append(y[mk].astype(int))
                res[(k, m)][1].append(p[mk])
            line += " | " + k + " " + " ".join(f"{m} {cohen_kappa_score(y[mk].astype(int), FU.assign(*sc[m])[mk]):+.2f}" for m in models)
        print(line, flush=True)
    print()
    for (k, m), (ys, ps) in res.items():
        a, b = np.concatenate(ys), np.concatenate(ps)
        per = [cohen_kappa_score(u, w) for u, w in zip(ys, ps)]
        print(f"{k:<7} {m:<10} 합산 κ {cohen_kappa_score(a, b):+.3f} 밤평균 {np.mean(per):+.3f} (최저 {min(per):+.3f}) 정확도 {accuracy_score(a, b):.3f}", flush=True)


if __name__ == "__main__":
    main()
