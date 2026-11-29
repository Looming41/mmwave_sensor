"""
정확도 올리기 실험: v1 점수 + 워치 전이 점수(ext_Wm)를 쌓아(스태킹) 3단계 확률을 만들고, 단계 전이 구조(HMM 비터비)로 디코딩.
평가: 16밤 한 밤 빼기. 쌓기 모델 학습용 v1 점수도 학습 밤 안에서 한 밤 빼기로 만든 값(평가 밤 정보 누설 없음).
디코딩 비교: fixed(기존 고정 비율) / argmax / viterbi(학습 밤 전이행렬) / viterbi+고정 비율 보정.
실행: python3 scripts/boost_acc.py
"""
import os
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import eval_radar_wifi_fusion as FU  # noqa: E402
import stage_calib_v4 as V  # noqa: E402
import transfer_watch as TW  # noqa: E402

OOF = os.path.join(V.ROOT, "data", "processed", "boost_acc_oof.pkl")
N = V.NIGHTS


def v1_oof(D):
    """(평가밤 te, 밤 s) -> te와 s를 모두 뺀 밤으로 학습한 v1의 s 점수. te==s는 te만 뺀 점수."""
    S = pickle.load(open(OOF, "rb")) if os.path.exists(OOF) else {}
    for te in N:
        for s in N:
            if (te, s) in S:
                continue
            tr = [u for u in N if u not in (te, s)]
            S[(te, s)] = V.fit_pair(D, tr, "v1")(s)
        pickle.dump(S, open(OOF, "wb"))
        print(f"OOF {te} 완료", flush=True)
    return S


def feat(v, e, n):
    f = {"v_d": FU.rank(v[0]), "v_r": FU.rank(V.smooth(v[1], 20)), "e_d": FU.rank(e[0]), "e_r": FU.rank(V.smooth(e[1], 20))}
    for k in list(f):
        f[k + "_s9"] = V.smooth(f[k], 9)
        f[k + "_s31"] = V.smooth(f[k], 31)
    t = np.arange(n) / n
    f.update(t=t, t2=t ** 2, t3=t ** 3)
    return pd.DataFrame(f)


def viterbi(P, A, prior):
    L = np.log(P + 1e-9) - np.log(prior + 1e-9)
    lA = np.log(A + 1e-9)
    n = len(L)
    d = np.zeros((n, 3))
    bp = np.zeros((n, 3), int)
    d[0] = L[0]
    for i in range(1, n):
        x = d[i - 1][:, None] + lA
        bp[i] = x.argmax(0)
        d[i] = x.max(0) + L[i]
    out = np.zeros(n, int)
    out[-1] = d[-1].argmax()
    for i in range(n - 1, 0, -1):
        out[i - 1] = bp[i, out[i]]
    return out


def main():
    D = V.load()
    raw = TW.radar_raw()
    W = TW.walch_nights()
    cols = [c for c in W[0][1].columns if not c.startswith("h_")]
    md, mr = TW.fit_ext(W, cols)
    E = {s: (md.predict_proba(TW.feats(*raw[s])[cols])[:, 1], mr.predict_proba(TW.feats(*raw[s])[cols])[:, 1]) for s in N}
    S = v1_oof(D)
    names = ["fixed_v1", "fixed_ens", "stack_fixed", "stack_argmax", "stack_vit", "stack_vit_bias"]
    res = {k: ([], []) for k in names}
    for te in N:
        tr = [s for s in N if s != te]
        y = D[te]["y"]
        m = ~np.isnan(y)
        Xtr = pd.concat([feat(S[(te, s)], E[s], len(D[s]["y"]))[~np.isnan(D[s]["y"])] for s in tr])
        ytr = np.concatenate([D[s]["y"][~np.isnan(D[s]["y"])] for s in tr]).astype(int)
        clf = LogisticRegression(C=0.1, max_iter=5000).fit(Xtr, ytr)
        Xte = feat(S[(te, te)], E[te], len(y))
        Pp = clf.predict_proba(Xte)
        prior = np.bincount(ytr, minlength=3) / len(ytr)
        A = np.ones((3, 3))
        for s in tr:
            ys = D[s]["y"]
            for a, b in zip(ys[:-1], ys[1:]):
                if not (np.isnan(a) or np.isnan(b)):
                    A[int(a), int(b)] += 1
        A /= A.sum(1, keepdims=True)
        v = S[(te, te)]
        sv = (FU.rank(v[0]), FU.rank(V.smooth(v[1], 20)))
        se = (FU.rank(E[te][0]), FU.rank(V.smooth(E[te][1], 20)))
        pr = {
            "fixed_v1": FU.assign(*sv),
            "fixed_ens": FU.assign((sv[0] + se[0]) / 2, (sv[1] + se[1]) / 2),
            "stack_fixed": FU.assign(FU.rank(Pp[:, 1]), FU.rank(Pp[:, 2] / (Pp[:, 0] + Pp[:, 2] + 1e-9))),
            "stack_argmax": Pp.argmax(1),
            "stack_vit": viterbi(Pp, A, prior),
            # 사후확률을 사전확률로 나눈 뒤 다시 사전 곱 -> 소수 단계(Deep/REM) 덜 묻히게 사전 반만 제거
            "stack_vit_bias": viterbi(Pp, A, np.sqrt(prior)),
        }
        line = f"{te:<12}"
        for k in names:
            res[k][0].append(y[m].astype(int))
            res[k][1].append(pr[k][m])
            line += f" {k} {cohen_kappa_score(y[m].astype(int), pr[k][m]):+.3f}/{accuracy_score(y[m].astype(int), pr[k][m]):.2f}"
        print(line, flush=True)
    print()
    for k in names:
        ys, ps = res[k]
        a, b = np.concatenate(ys), np.concatenate(ps)
        per = [cohen_kappa_score(u, w) for u, w in zip(ys, ps)]
        print(f"{k:<15} 합산 κ {cohen_kappa_score(a, b):+.3f} 밤평균 {np.mean(per):+.3f} (최저 {min(per):+.3f}) 정확도 {accuracy_score(a, b):.3f} "
              f"Light F1 {f1_score(a == 0, b == 0):.2f} Deep F1 {f1_score(a == 1, b == 1):.2f} REM F1 {f1_score(a == 2, b == 2):.2f} "
              f"예측 비율 {np.round(np.bincount(b, minlength=3) / len(b), 2)}")


if __name__ == "__main__":
    main()
