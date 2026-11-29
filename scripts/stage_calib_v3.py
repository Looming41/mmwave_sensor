"""
수면 3단계 보정 v3: 구조적 원인 두 가지를 직접 겨냥한다(v2의 특징·모델 늘리기는 과적합으로 실패).
  A 기준 v1: Deep=B+P 로지스틱, REM=P 로지스틱(20에폭 평활), 고정 비율 배정
  B 수면 주기 순서(HMM): A의 확률을 3단계 확률로 바꾸고, 학습 밤 밴드 라벨에서 배운 단계 전이 확률로 Viterbi 경로 복원
     (밤 전체 단계 비율은 학습 밤 평균으로 맞춤)
  C 위치별 모델: 레이더 위치 조정 후 밤(9·10·11)만으로 학습해 그 밤들끼리 한 밤 빼기
  D 가중 학습: 전 밤으로 학습하되 위치 조정 후 밤 가중치 3배
평가: 위상 있는 8밤(2·4·5·6·7·9·10·11) 한 밤 빼기. 모든 설정 결과를 그대로 출력(골라 쓰지 않음).
특징은 stage_calib_v2 캐시(data/processed/stage_calib_v2_cache.pkl) 사용.

결과(2026-11-04): 8밤 한 밤 빼기 A 기준 0.187 > B HMM 0.155 > D 가중 0.148 > B+D 0.118.
  위치 조정 후 3밤: A 0.152 > C(그 밤들만 학습) 0.121, HMM 0.103. 모든 시도가 기준보다 낮음.
  밤별 κ 편차(0.06~0.28)가 방법 간 차이보다 커서, 현재 신호로는 학습 방식 변경으로 얻을 정보가 없다고 판단.

사용법: python3 scripts/stage_calib_v3.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import eval_radar_wifi_fusion as FU  # noqa: E402
import stage_calib_v2 as V2  # noqa: E402

ALL = V2.DEV + V2.TEST
NEW = V2.TEST  # 레이더 위치 조정 후
SMOOTH = 20


def fit(D, tr, w_new=1.0):
    ok = {s: ~np.isnan(D[s]["y"]) for s in tr}
    wt = lambda s, n: np.full(n, w_new if s in NEW else 1.0)
    Xd = pd.concat([V2.X_of(D, s, ["B", "P"])[ok[s]] for s in tr])
    yd = np.concatenate([D[s]["y"][ok[s]] == 1 for s in tr])
    md = LogisticRegression(C=1e-3, max_iter=5000).fit(Xd, yd, sample_weight=np.concatenate([wt(s, ok[s].sum()) for s in tr]))
    nd = {s: ok[s] & (D[s]["y"] != 1) for s in tr}
    Xr = pd.concat([D[s]["P"][nd[s]] for s in tr])
    yr = np.concatenate([D[s]["y"][nd[s]] == 2 for s in tr])
    mr = LogisticRegression(C=1e-2, max_iter=5000).fit(Xr, yr, sample_weight=np.concatenate([wt(s, nd[s].sum()) for s in tr]))
    return md, mr


def probs(D, s, md, mr):
    pdp = md.predict_proba(V2.X_of(D, s, ["B", "P"]))[:, 1]
    prem = pd.Series(mr.predict_proba(D[s]["P"])[:, 1]).rolling(SMOOTH, min_periods=1, center=True).mean().values
    return pdp, prem


def trans_matrix(D, tr):
    C = np.ones((3, 3))  # 라플라스 평활
    for s in tr:
        y = D[s]["y"]
        for a, b in zip(y[:-1], y[1:]):
            if not (np.isnan(a) or np.isnan(b)):
                C[int(a), int(b)] += 1
    return C / C.sum(1, keepdims=True)


def viterbi(P, A, prior):
    T = len(P)
    lp, lA = np.log(P + 1e-9), np.log(A)
    dp = np.log(prior + 1e-9) + lp[0]
    bp = np.zeros((T, 3), int)
    for t in range(1, T):
        cand = dp[:, None] + lA
        bp[t] = cand.argmax(0)
        dp = cand.max(0) + lp[t]
    path = [int(dp.argmax())]
    for t in range(T - 1, 0, -1):
        path.append(bp[t, path[-1]])
    return np.array(path[::-1])


def hmm_pred(D, tr, te, md, mr):
    """순위 점수 -> 3단계 확률(학습 밤 비율에 맞춰 보정) -> 전이 확률로 Viterbi."""
    pdp, prem = probs(D, te, md, mr)
    rd, rr = FU.rank(pdp), FU.rank(prem)
    Pm = np.column_stack([(1 - rd) * (1 - rr), rd, (1 - rd) * rr]) + 1e-3
    lab = np.concatenate([D[s]["y"][~np.isnan(D[s]["y"])] for s in tr]).astype(int)
    prior = np.bincount(lab, minlength=3) / len(lab)
    # 각 단계의 평균 확률이 학습 밤 비율과 같아지도록 열 보정(두 번 반복)
    for _ in range(2):
        Pm = Pm * (prior / Pm.mean(0))
        Pm = Pm / Pm.sum(1, keepdims=True)
    return viterbi(Pm, trans_matrix(D, tr), prior)


def evaluate(D, nights, predict):
    ys, ps = [], []
    for te in nights:
        y = D[te]["y"]
        m = ~np.isnan(y)
        p = predict(te)
        ys.append(y[m].astype(int))
        ps.append(p[m])
    y, p = np.concatenate(ys), np.concatenate(ps)
    per = [round(cohen_kappa_score(a, b), 3) for a, b in zip(ys, ps)]
    return (f"κ {cohen_kappa_score(y, p):+.3f} 정확도 {accuracy_score(y, p):.3f} 매크로F1 {f1_score(y, p, average='macro'):.3f} "
            f"Deep F1 {f1_score(y == 1, p == 1):.2f} REM F1 {f1_score(y == 2, p == 2):.2f} | 밤별 κ {per}")


def main():
    D = V2.load_all()

    def base(te, pool=ALL, w=1.0):
        md, mr = fit(D, [s for s in pool if s != te], w)
        pdp, prem = probs(D, te, md, mr)
        return FU.assign(FU.rank(pdp), FU.rank(prem))

    def hmm(te, pool=ALL, w=1.0):
        tr = [s for s in pool if s != te]
        md, mr = fit(D, tr, w)
        return hmm_pred(D, tr, te, md, mr)

    print("=== 8밤 한 밤 빼기 ===")
    print("A 기준 v1          ", evaluate(D, ALL, base), flush=True)
    print("B HMM 주기 순서     ", evaluate(D, ALL, hmm), flush=True)
    print("D 위치조정 밤 3배    ", evaluate(D, ALL, lambda te: base(te, w=3.0)), flush=True)
    print("B+D               ", evaluate(D, ALL, lambda te: hmm(te, w=3.0)), flush=True)
    print("\n=== 위치 조정 후 3밤(9·10·11)만 평가 ===")
    print("A 전체 밤 학습      ", evaluate(D, NEW, base), flush=True)
    print("B HMM             ", evaluate(D, NEW, hmm), flush=True)
    print("C 위치조정 밤만 학습  ", evaluate(D, NEW, lambda te: base(te, pool=NEW)), flush=True)
    print("C+B               ", evaluate(D, NEW, lambda te: hmm(te, pool=NEW)), flush=True)
    print("D 3배 가중         ", evaluate(D, NEW, lambda te: base(te, w=3.0)), flush=True)


if __name__ == "__main__":
    main()
