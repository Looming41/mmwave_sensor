"""
wav2sleep(사전학습, 우리 밤 학습 0) 출력 평가 + 기존 최고(지문 지움 CORAL 로지스틱 + 워치 점수)와 결합.
  w2s_*_argmax  Wake 제외 L/D/R 중 최대
  w2s_*_fixed   Deep 점수=p_deep, REM 점수=p_rem/(p_light+p_rem), 기존 고정 비율 배정
  best          coral lr+watch (κ 0.210)
  best+w2s      best와 w2s 점수 순위 평균
  stack         16밤 한 밤 빼기 로지스틱(best 점수 + w2s 확률 + 평활) -> 고정 비율
실행: python3 scripts/eval_w2s.py
"""
import os
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import defingerprint as DF  # noqa: E402
import eval_radar_wifi_fusion as FU  # noqa: E402
import stage_calib_v4 as V  # noqa: E402
import transfer_watch as TW  # noqa: E402

N = V.NIGHTS
W2S = pickle.load(open(os.path.join(V.ROOT, "data", "processed", "w2s_probs.pkl"), "rb"))
BEST_CACHE = os.path.join(V.ROOT, "data", "processed", "best_coral_scores.pkl")


def w2s_scores(p, w=1):
    pd_ = V.smooth(p[:, 2], w)
    pr = V.smooth(p[:, 3] / (p[:, 1] + p[:, 3] + 1e-9), w)
    return FU.rank(pd_), FU.rank(pr)


def best_scores(D):
    if os.path.exists(BEST_CACHE):
        return pickle.load(open(BEST_CACHE, "rb"))
    raw = TW.radar_raw()
    W = TW.walch_nights()
    cols = [c for c in W[0][1].columns if not c.startswith("h_")]
    emd, emr = TW.fit_ext(W, cols)
    E = {s: (FU.rank(emd.predict_proba(TW.feats(*raw[s])[cols])[:, 1]),
             FU.rank(V.smooth(emr.predict_proba(TW.feats(*raw[s])[cols])[:, 1], 20))) for s in N}
    R = {s: V.X(D, s, ["B", "P"]).fillna(0.5).values for s in N}
    out = {}
    for te in N:  # 각 평가 밤 te 기준으로 학습 밤(te 제외)만 써서 모든 밤 점수 계산(쌓기용 OOF는 te 외 밤에 대해 근사)
        tr = [s for s in N if s != te]
        Z = DF.transform("coral", R, tr)
        ok = {s: ~np.isnan(D[s]["y"]) for s in tr}
        nd = {s: ok[s] & (D[s]["y"] != 1) for s in tr}
        md = LogisticRegression(C=1e-3, max_iter=5000).fit(np.vstack([Z[s][ok[s]] for s in tr]), np.concatenate([D[s]["y"][ok[s]] == 1 for s in tr]))
        mr = LogisticRegression(C=1e-2, max_iter=5000).fit(np.vstack([Z[s][nd[s]] for s in tr]), np.concatenate([D[s]["y"][nd[s]] == 2 for s in tr]))
        out[te] = ((FU.rank(md.predict_proba(Z[te])[:, 1]) + E[te][0]) / 2,
                   (FU.rank(V.smooth(mr.predict_proba(Z[te])[:, 1], 20)) + E[te][1]) / 2)
        print("best", te, flush=True)
    pickle.dump(out, open(BEST_CACHE, "wb"))
    return out


def main():
    D = V.load()
    B = best_scores(D)
    names = []
    res = {}

    def add(name, te, pred, y, m):
        if name not in res:
            res[name] = ([], [])
            names.append(name)
        res[name][0].append(y[m].astype(int))
        res[name][1].append(pred[m])

    auc = {}
    for te in N:
        y = D[te]["y"]
        m = ~np.isnan(y)
        for v in W2S[te]:
            p = W2S[te][v]
            add(f"w2s_{v}_argmax", te, p[:, 1:].argmax(1), y, m)
            for w in (1, 5):
                add(f"w2s_{v}_fixed_s{w}", te, FU.assign(*w2s_scores(p, w)), y, m)
            nd = m & (y != 1)
            auc.setdefault(v, ([], [])) [0].append(roc_auc_score(y[m] == 1, p[m, 2]))
            auc[v][1].append(roc_auc_score(y[nd] == 2, (p[:, 3] / (p[:, 1] + p[:, 3]))[nd]))
        add("best", te, FU.assign(*B[te]), y, m)
        for v in ("thx", "thx_ppg"):
            sw = w2s_scores(W2S[te][v], 5)
            for a in (0.33, 0.5, 0.67):
                add(f"best+w2s_{v}_a{a}", te, FU.assign(a * sw[0] + (1 - a) * B[te][0], a * sw[1] + (1 - a) * B[te][1]), y, m)
        # 쌓기: 학습 밤의 best 점수(각 밤을 평가 밤으로 둘 때 만든 값 = 그 밤 학습 안 함) + w2s 확률
        def F(s):
            p = W2S[s]["thx_ppg"]
            f = {"bd": B[s][0], "br": B[s][1], "wd": FU.rank(p[:, 2]), "wr": FU.rank(p[:, 3] / (p[:, 1] + p[:, 3])),
                 "ww": FU.rank(p[:, 0]), "t": np.arange(len(p)) / len(p)}
            for k in ("bd", "br", "wd", "wr"):
                f[k + "_s9"] = V.smooth(f[k], 9)
            return pd.DataFrame(f)
        tr = [s for s in N if s != te]
        ok = {s: ~np.isnan(D[s]["y"]) for s in tr}
        X = pd.concat([F(s)[ok[s]] for s in tr])
        Y = np.concatenate([D[s]["y"][ok[s]] for s in tr]).astype(int)
        clf = LogisticRegression(C=0.1, max_iter=5000).fit(X, Y)
        P_ = clf.predict_proba(F(te))
        add("stack", te, FU.assign(FU.rank(P_[:, 1]), FU.rank(P_[:, 2] / (P_[:, 0] + P_[:, 2]))), y, m)
        add("stack_argmax", te, P_.argmax(1), y, m)
    for v, (a, b) in auc.items():
        print(f"w2s {v}: Deep AUC {np.mean(a):.3f}  REM(vs Light) AUC {np.mean(b):.3f}")
    print()
    for n in names:
        ys, ps = res[n]
        a, b = np.concatenate(ys), np.concatenate(ps)
        per = [cohen_kappa_score(u, w) for u, w in zip(ys, ps)]
        print(f"{n:<22} 합산 κ {cohen_kappa_score(a, b):+.3f} 밤평균 {np.mean(per):+.3f} (최저 {min(per):+.3f}) 정확도 {accuracy_score(a, b):.3f} "
              f"Deep F1 {f1_score(a == 1, b == 1):.2f} REM F1 {f1_score(a == 2, b == 2):.2f}", flush=True)


if __name__ == "__main__":
    main()
