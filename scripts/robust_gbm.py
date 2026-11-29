"""
일반화 부스팅: 밤별로 방향이 일관된 특징만 고르고(학습 밤 기준), 단조 제약 + 얕은 나무 + 큰 잎 + 평활 특징으로 '그 밤 전용 규칙'을 막는다.
평가: 16밤 한 밤 빼기. 특징 선택도 학습 밤만으로 함.
실행: python3 scripts/robust_gbm.py
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import boost_acc as BA  # noqa: E402
import eval_radar_wifi_fusion as FU  # noqa: E402
import stage_calib_v4 as V  # noqa: E402
import transfer_watch as TW  # noqa: E402

N = V.NIGHTS


def pool(D, E, s):
    X = V.X(D, s, ["B", "P"]).reset_index(drop=True)
    n = len(X)
    X = X.apply(lambda c: FU.rank(c.values))
    S = X.rolling(9, min_periods=1, center=True).mean().add_suffix("_s9")
    L = X.rolling(31, min_periods=1, center=True).mean().add_suffix("_s31")
    ex = pd.DataFrame({"e_d": FU.rank(E[s][0]), "e_r": FU.rank(V.smooth(E[s][1], 20)), "t": np.arange(n) / n})
    return pd.concat([X, S, L, ex], axis=1)


def select(Xs, ys, k, cons):
    """학습 밤별 AUC 방향이 cons 비율 이상 같은 특징 중 평균 효과 큰 k개, 방향 부호와 함께."""
    A = []
    for X, y in zip(Xs, ys):
        if y.sum() < 10 or (~y).sum() < 10:
            continue
        A.append([roc_auc_score(y, X[c].fillna(0.5)) - 0.5 for c in X.columns])
    A = np.array(A)
    sign = np.sign(np.median(A, 0))
    agree = (np.sign(A) == sign).mean(0)
    eff = np.abs(np.mean(A, 0))
    score = np.where(agree >= cons, eff, -1)
    idx = np.argsort(-score)[:k]
    idx = idx[score[idx] > 0]
    if len(idx) < 3:  # 일관된 특징이 거의 없으면(REM) 일치율 높은 순 3개
        idx = np.argsort(-(agree + eff))[:3]
    return [Xs[0].columns[i] for i in idx], [int(sign[i]) for i in idx]


def gb(mono):
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=2, min_samples_leaf=800,
                                          l2_regularization=10.0, monotonic_cst=mono, random_state=0)


def main():
    D = V.load()
    raw = TW.radar_raw()
    W = TW.walch_nights()
    cols = [c for c in W[0][1].columns if not c.startswith("h_")]
    md, mr = TW.fit_ext(W, cols)
    E = {s: (md.predict_proba(TW.feats(*raw[s])[cols])[:, 1], mr.predict_proba(TW.feats(*raw[s])[cols])[:, 1]) for s in N}
    PL = {s: pool(D, E, s) for s in N}
    print(f"후보 특징 {PL[N[0]].shape[1]}개", flush=True)
    cfgs = [(k, c) for k in (8, 20, 40) for c in (0.8, 0.9)]
    res = {cf: ([], []) for cf in cfgs}
    chosen = {}
    for te in N:
        tr = [s for s in N if s != te]
        ok = {s: ~np.isnan(D[s]["y"]) for s in tr}
        y = D[te]["y"]
        m = ~np.isnan(y)
        line = f"{te:<12}"
        for k, c in cfgs:
            fd, sd = select([PL[s][ok[s]] for s in tr], [D[s]["y"][ok[s]] == 1 for s in tr], k, c)
            nd = {s: ok[s] & (D[s]["y"] != 1) for s in tr}
            fr, sr = select([PL[s][nd[s]] for s in tr], [D[s]["y"][nd[s]] == 2 for s in tr], k, c)
            mdl = gb(sd).fit(pd.concat([PL[s][fd][ok[s]] for s in tr]), np.concatenate([D[s]["y"][ok[s]] == 1 for s in tr]))
            mrl = gb(sr).fit(pd.concat([PL[s][fr][nd[s]] for s in tr]), np.concatenate([D[s]["y"][nd[s]] == 2 for s in tr]))
            p = FU.assign(FU.rank(mdl.predict_proba(PL[te][fd])[:, 1]), FU.rank(V.smooth(mrl.predict_proba(PL[te][fr])[:, 1], 20)))
            res[(k, c)][0].append(y[m].astype(int))
            res[(k, c)][1].append(p[m])
            line += f" | k{k} c{c} {cohen_kappa_score(y[m].astype(int), p[m]):+.3f}/{accuracy_score(y[m], p[m]):.0%}"
            chosen[(te, k, c)] = (fd, fr)
        print(line, flush=True)
    print()
    for cf, (ys, ps) in res.items():
        a, b = np.concatenate(ys), np.concatenate(ps)
        per = [cohen_kappa_score(u, w) for u, w in zip(ys, ps)]
        print(f"k{cf[0]} c{cf[1]}: 합산 κ {cohen_kappa_score(a, b):+.3f} 밤평균 {np.mean(per):+.3f} (최저 {min(per):+.3f}) 정확도 {accuracy_score(a, b):.3f} "
              f"Deep F1 {f1_score(a == 1, b == 1):.2f} REM F1 {f1_score(a == 2, b == 2):.2f}")
    fd, fr = chosen[(N[-1], 8, 0.9)]
    print("REM 일치율 기준 미달 시 상위 3개 사용")
    print("예: 19일차 평가 때 고른 Deep 특징", fd, "REM 특징", fr)


if __name__ == "__main__":
    main()
