"""
수면 3단계 보정 v4: 밴드가 있는 모든 밤(2·4·5·6·7·9~19일차, 16밤)으로 방법을 같은 조건에서 비교한다.
평가: 한 밤 빼기(LONO). 평가 밤은 학습에 전혀 안 씀. 밤별 κ와 합산 κ, 정확도, Deep/REM F1 출력.
후보:
  v1      Deep=B+P 로지스틱(C=1e-4), REM=P 로지스틱(C=1e-2), REM 20에폭 평활 (현재 대시보드 모델)
  gbm     B+P+W 부스팅(현재 '보정 부스팅'과 같은 설정)
  gbm_reg 같은 특징, 더 강한 규제(얕은 나무, 큰 잎, L2)
  lr_all  B+P+W+T 로지스틱(C=1e-3)
  ens     v1과 gbm_reg 순위 평균
  ens_s   ens + Deep 점수 5에폭 평활
  *_lost  레이더 놓친 에폭(재실<0.5)은 점수를 중간값으로(대조C 규칙)
배정은 기존 고정 비율(Deep 0.35, 비Deep 중 REM 0.28).
결과(2026-11-15, 16밤 LONO): v1 합산 κ 0.178(정확도 0.479, 최저 밤 +0.044) ≈ ens 0.184 > lr_all 0.150 > gbm 0.135 = gbm_reg 0.135.
  부스팅은 새 밤에서 v1보다 낮고 최악 밤이 음수 -> 대시보드는 v1 유지, 16밤 전부로 재학습(재실 80% 기준 폐지: 17일차 κ -0.055 -> 0.121).
  놓친 에폭 중간값 규칙(_lost)은 모든 모델에서 손해.
특징 캐시: data/processed/stage_calib_v4_cache.pkl

사용법: python3 scripts/stage_calib_v4.py
"""
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import eval_radar_wifi_fusion as FU  # noqa: E402
import fit_stage_to_band as f  # noqa: E402
import fit_three_stage as T  # noqa: E402
import predict_stage_from_sensor as P  # noqa: E402
import rem_phase_features as R  # noqa: E402
import stage_calib_v2 as V2  # noqa: E402
import stage_opt_lib as L  # noqa: E402
import wifi_stage_features as W  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
NIGHTS = V2.DEV + V2.TEST + [f"M01_night{i}" for i in range(12, 20)]
CACHE = os.path.join(ROOT, "data", "processed", "stage_calib_v4_cache.pkl")


def load():
    D = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
    miss = [s for s in NIGHTS if s not in D]
    if miss:
        PH = R.load_phase()
        wcols = None
        for s in miss:
            ep, _ = P.table_from_mm(s, None, None)
            n = len(ep)
            wp = os.path.join(ROOT, "data", "own", s, "wifi_feats.csv")
            Wf = pd.read_csv(wp) if os.path.exists(wp) else None
            Wb = FU.wifi_block(Wf).reset_index(drop=True) if Wf is not None and len(Wf) == n else None
            D[s] = {"y": ep.stage.map(f.LAB).values, "B": L.big_features(ep).add_prefix("B_").reset_index(drop=True),
                    "P": T.phase_block(R.feats_at(ep.t.values, PH)).reset_index(drop=True), "W": Wb,
                    "T": pd.DataFrame({"T_frac": np.arange(n) / n, "T_min": ep.min_since.values / 480}),
                    "pres": ep.pres.values}
            print(f"{s}: 에폭 {n}, 재실 {np.mean(ep.pres.values >= 0.5):.0%}, WiFi {'있음' if Wb is not None else '없음'}", flush=True)
        wcols = next(D[s]["W"].columns for s in D if D[s]["W"] is not None)
        for s in D:
            if D[s]["W"] is None:
                D[s]["W"] = pd.DataFrame(0.5, index=range(len(D[s]["y"])), columns=wcols)
        pickle.dump(D, open(CACHE, "wb"))
    return D


def X(D, s, blocks):
    return pd.concat([D[s][b] for b in blocks], axis=1)


def gbm(reg):
    if reg:
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03, max_depth=3, min_samples_leaf=300,
                                              l2_regularization=5.0, random_state=0)
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, random_state=0)


def fit_pair(D, tr, kind):
    ok = {s: ~np.isnan(D[s]["y"]) for s in tr}
    nd = {s: ok[s] & (D[s]["y"] != 1) for s in tr}
    if kind == "v1":
        bd, br = ["B", "P"], ["P"]
        cd, cr = (lambda: LogisticRegression(C=1e-4, max_iter=5000)), (lambda: LogisticRegression(C=1e-2, max_iter=5000))
    elif kind == "lr_all":
        bd = br = ["B", "P", "W", "T"]
        cd = cr = lambda: LogisticRegression(C=1e-3, max_iter=5000)
    else:
        bd = br = ["B", "P", "W"]
        cd = cr = lambda: gbm(kind == "gbm_reg")
    md = cd().fit(pd.concat([X(D, s, bd)[ok[s]] for s in tr]), np.concatenate([D[s]["y"][ok[s]] == 1 for s in tr]))
    mr = cr().fit(pd.concat([X(D, s, br)[nd[s]] for s in tr]), np.concatenate([D[s]["y"][nd[s]] == 2 for s in tr]))
    return lambda s: (md.predict_proba(X(D, s, bd))[:, 1], mr.predict_proba(X(D, s, br))[:, 1])


def smooth(x, w):
    return pd.Series(x).rolling(w, min_periods=1, center=True).mean().values


def main():
    D = load()
    base = ("v1", "gbm", "gbm_reg", "lr_all")
    names = list(base) + ["ens", "ens_s"]
    names += [n + "_lost" for n in names]
    res = {n: ([], []) for n in names}
    for te in NIGHTS:
        tr = [s for s in NIGHTS if s != te]
        sc = {}
        for k in base:
            pdp, prem = fit_pair(D, tr, k)(te)
            sc[k] = (FU.rank(pdp), FU.rank(smooth(prem, 20)))
        sc["ens"] = ((sc["v1"][0] + sc["gbm_reg"][0]) / 2, (sc["v1"][1] + sc["gbm_reg"][1]) / 2)
        sc["ens_s"] = (smooth(sc["ens"][0], 5), sc["ens"][1])
        gone = D[te]["pres"] < 0.5
        for k in list(sc):
            sc[k + "_lost"] = (np.where(gone, 0.5, sc[k][0]), np.where(gone, 0.5, sc[k][1]))
        y = D[te]["y"]
        m = ~np.isnan(y)
        line = f"{te:<12} 재실 {np.mean(~gone):.0%} |"
        for n in names:
            p = FU.assign(*sc[n])
            res[n][0].append(y[m].astype(int))
            res[n][1].append(p[m])
            if not n.endswith("_lost"):
                line += f" {n} {cohen_kappa_score(y[m].astype(int), p[m]):+.3f}"
        print(line, flush=True)
    print()
    for n in names:
        ys, ps = res[n]
        y, p = np.concatenate(ys), np.concatenate(ps)
        per = [cohen_kappa_score(a, b) for a, b in zip(ys, ps)]
        print(f"{n:<14} 합산 κ {cohen_kappa_score(y, p):+.3f} 밤평균 κ {np.mean(per):+.3f} (최저 {min(per):+.3f}) 정확도 {accuracy_score(y, p):.3f} "
              f"Deep F1 {f1_score(y == 1, p == 1):.2f} REM F1 {f1_score(y == 2, p == 2):.2f} | 최근 8밤(12~19) κ {cohen_kappa_score(np.concatenate(ys[8:]), np.concatenate(ps[8:])):+.3f}")


if __name__ == "__main__":
    main()
