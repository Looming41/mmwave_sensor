"""
수면 3단계 보정 v2: 가능한 특징 묶음을 모두 비교하고, 설정 선택과 최종 평가를 분리한다.
  개발 밤(설정 선택): 2·4·5·6·7일차 (한 밤 빼기 합산 κ로 고름)
  시험 밤(최종 평가, 선택에 전혀 안 씀): 9·10·11일차 (레이더 위치 조정 후 새 밤)
  1일차(원본 위상 없음), 3일차(밴드 없음), 8일차(레이더 놓침 44%)는 제외.
특징 묶음(전부 30초 에폭, 밤 안 순위 정규화):
  B 레이더 내장값 97개(stage_opt_lib.big_features), P 원본 위상(rem_phase_features + fit_three_stage.phase_block),
  W WiFi CSI(wifi_stage_features + eval_radar_wifi_fusion.wifi_block, 없는 밤은 0.5),
  S 수면 주기 구조(Deep 확률의 앞뒤 흐름, fit_three_stage.struct_block; 학습 밤은 그 밤을 뺀 Deep 모델로 만들어 누설 방지), T 밤 경과 시간
Deep 모델 후보 x REM 모델 후보 x REM 점수 평활 창을 비교. 단계 배정은 기존과 같은 고정 비율(Deep 0.35, 비Deep 중 REM 0.28).

결과(2026-11-04, 72개 설정): 개발 1위 BPWT-gbm/P-lr/10 개발 κ 0.235(기준 v1 0.199)였지만 시험 밤 9·10·11에서 κ 0.121로 무너짐.
  기준 v1(BP-lr/P-lr/20)이 시험 밤 κ 0.223(정확도 0.515, Deep F1 0.55, REM F1 0.32)으로 가장 좋았음 -> 복잡한 모델·WiFi·시간 특징은 과적합, v1 유지.
  시험 밤 REM AUC 0.51~0.52: 위치 조정 후 밤에서 REM 특징이 옮겨 가지 않음.

사용법: python3 scripts/stage_calib_v2.py
"""
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import eval_radar_wifi_fusion as FU  # noqa: E402
import fit_stage_to_band as f  # noqa: E402
import fit_three_stage as T  # noqa: E402
import predict_stage_from_sensor as P  # noqa: E402
import rem_phase_features as R  # noqa: E402
import stage_opt_lib as L  # noqa: E402
import wifi_stage_features as W  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
DEV = ["M01_night2", "M01_night4", "M01_night5", "M01_night6", "M01_night7"]
TEST = ["M01_night9", "M01_night10", "M01_night11"]
CACHE = os.path.join(ROOT, "data", "processed", "stage_calib_v2_cache.pkl")
DEEP_FRAC, REM_FRAC = 0.35, 0.28


def load_all():
    if os.path.exists(CACHE):
        D = pickle.load(open(CACHE, "rb"))
        if all(s in D for s in DEV + TEST):
            return D
    PH = R.load_phase()
    D = {}
    for s in DEV + TEST:
        ep, _ = P.table_from_mm(s, None, None)
        y = ep.stage.map(f.LAB).values
        B = L.big_features(ep).add_prefix("B_").reset_index(drop=True)
        Pb = T.phase_block(R.feats_at(ep.t.values, PH)).reset_index(drop=True)
        wpath = os.path.join(ROOT, "data", "own", s, "wifi_feats.csv")
        Wf = pd.read_csv(wpath) if os.path.exists(wpath) else None
        Wb = FU.wifi_block(Wf).reset_index(drop=True) if Wf is not None and len(Wf) == len(ep) else None
        n = len(ep)
        Tb = pd.DataFrame({"T_frac": np.arange(n) / n, "T_min": ep.min_since.values / 480})
        D[s] = {"y": y, "B": B, "P": Pb, "W": Wb, "T": Tb, "pres": ep.pres.values}
        print(f"{s}: 에폭 {n}, WiFi {'있음' if Wb is not None else '없음'}", flush=True)
    wcols = next(D[s]["W"].columns for s in D if D[s]["W"] is not None)
    for s in D:
        if D[s]["W"] is None:
            D[s]["W"] = pd.DataFrame(0.5, index=range(len(D[s]["y"])), columns=wcols)
    pickle.dump(D, open(CACHE, "wb"))
    return D


def X_of(D, s, blocks, extra=None):
    parts = [D[s][b] for b in blocks if b in ("B", "P", "W", "T")]
    if extra is not None:
        parts.append(extra)
    return pd.concat(parts, axis=1)


def fit_clf(kind, X, y):
    if kind == "gbm":
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=60,
                                              l2_regularization=1.0, random_state=0).fit(X, y)
    return LogisticRegression(C={"lr": 1e-3, "lr_hi": 1e-2}[kind], max_iter=5000).fit(X, y)


def deep_prob(D, tr, te, cfg):
    blocks, kind = cfg
    ok = {s: ~np.isnan(D[s]["y"]) for s in tr}
    X = pd.concat([X_of(D, s, blocks)[ok[s]] for s in tr])
    y = np.concatenate([D[s]["y"][ok[s]] == 1 for s in tr])
    return fit_clf(kind, X, y).predict_proba(X_of(D, te, blocks))[:, 1]


def run(D, tr_pool, te, dcfg, rcfg, smooth):
    """te 밤 예측. 학습 밤의 S(구조) 특징은 그 밤을 뺀 Deep 모델 확률로 만든다."""
    pdp_te = deep_prob(D, tr_pool, te, dcfg)
    rblocks, rkind = rcfg
    use_s = "S" in rblocks

    def rem_X(s, pdp):
        return X_of(D, s, rblocks, T.struct_block(pdp, len(D[s]["y"])).drop(columns=["T_frac", "T_frac2"]) if use_s else None)

    Xs, ys = [], []
    for s in tr_pool:
        pdp = deep_prob(D, [x for x in tr_pool if x != s], s, dcfg) if use_s else None
        m = ~np.isnan(D[s]["y"]) & (D[s]["y"] != 1)
        Xs.append(rem_X(s, pdp)[m])
        ys.append(D[s]["y"][m] == 2)
    mdl = fit_clf(rkind, pd.concat(Xs), np.concatenate(ys))
    prem = mdl.predict_proba(rem_X(te, pdp_te))[:, 1]
    prem = pd.Series(prem).rolling(smooth, min_periods=1, center=True).mean().values
    pred = FU.assign(FU.rank(pdp_te), FU.rank(prem))
    return pred, pdp_te, prem


def score(D, nights, preds):
    ys, ps, aucd, aucr = [], [], [], []
    for s in nights:
        y = D[s]["y"]
        m = ~np.isnan(y)
        pred, pdp, prem = preds[s]
        ys.append(y[m].astype(int))
        ps.append(pred[m])
        aucd.append(roc_auc_score(y[m] == 1, pdp[m]))
        nd = m & (y != 1)
        aucr.append(roc_auc_score(y[nd] == 2, prem[nd]))
    y, p = np.concatenate(ys), np.concatenate(ps)
    per = [cohen_kappa_score(a, b) for a, b in zip(ys, ps)]
    return {"kappa": cohen_kappa_score(y, p), "acc": accuracy_score(y, p), "f1": f1_score(y, p, average="macro"),
            "deep_f1": f1_score(y == 1, p == 1), "rem_f1": f1_score(y == 2, p == 2),
            "deep_auc": np.mean(aucd), "rem_auc": np.mean(aucr), "per": np.round(per, 3)}


def fmt(r):
    return (f"κ {r['kappa']:+.3f} 정확도 {r['acc']:.3f} 매크로F1 {r['f1']:.3f} Deep F1 {r['deep_f1']:.2f} REM F1 {r['rem_f1']:.2f} "
            f"| Deep AUC {r['deep_auc']:.2f} REM AUC {r['rem_auc']:.2f} | 밤별 κ {r['per']}")


def main():
    D = load_all()
    DEEP = {"BP-lr": (["B", "P"], "lr"), "BPW-lr": (["B", "P", "W"], "lr"), "BP-gbm": (["B", "P"], "gbm"),
            "BPWT-gbm": (["B", "P", "W", "T"], "gbm")}
    REM = {"P-lr": (["P"], "lr_hi"), "ST-lr": (["S", "T"], "lr_hi"), "SP-lr": (["S", "T", "P"], "lr_hi"),
           "SPW-lr": (["S", "T", "P", "W"], "lr_hi"), "SPW-gbm": (["S", "T", "P", "W"], "gbm"), "SBP-lr": (["S", "T", "B", "P"], "lr_hi")}
    SM = (10, 20, 40)
    res = []
    print("\n=== 개발 밤 한 밤 빼기 (설정 선택) ===", flush=True)
    for dn, dc in DEEP.items():
        for rn, rc in REM.items():
            for sm in SM:
                preds = {te: run(D, [s for s in DEV if s != te], te, dc, rc, sm) for te in DEV}
                r = score(D, DEV, preds)
                res.append((r["kappa"], dn, rn, sm, r))
                print(f"Deep {dn:<9} REM {rn:<8} 평활 {sm:>2} | {fmt(r)}", flush=True)
    res.sort(key=lambda x: -x[0])
    base = next(x for x in res if x[1] == "BP-lr" and x[2] == "P-lr" and x[3] == 20)
    print(f"\n기준(현재 v1 설정 BP-lr / P-lr / 20): 개발 κ {base[0]:+.3f}")
    print("개발 상위 5:")
    for k, dn, rn, sm, r in res[:5]:
        print(f"  {dn} / {rn} / {sm}: κ {k:+.3f}")
    print("\n=== 시험 밤 9·10·11 (개발 밤 전부로 학습, 선택에 안 씀) ===")
    for tag, (k, dn, rn, sm, _) in (("기준 v1", base), ("개발 1위", res[0]), ("개발 2위", res[1]), ("개발 3위", res[2])):
        preds = {te: run(D, DEV, te, DEEP[dn], REM[rn], sm) for te in TEST}
        print(f"{tag:<7} {dn}/{rn}/{sm}: {fmt(score(D, TEST, preds))}", flush=True)


if __name__ == "__main__":
    main()
