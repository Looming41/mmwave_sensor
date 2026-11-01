"""
레이더 + WiFi 융합 수면단계 평가. 레이더가 사람을 놓친 에폭(재실 < 0.5)은 WiFi 모델 점수로 대체한다.
  - 레이더: 3단계 모델 v1 중 그 밤을 학습에 안 쓴 버전 (6일차 -> v1_3night, 7일차 -> v1_4night, 8일차 -> v1(2·4·5·6·7))
  - WiFi : wifi_stage_features 특징(밤 안 순위 + 5/10/20에폭 평활)으로 L2 로지스틱, 평가 밤을 뺀 WiFi 밤들로 학습
  - 융합 A(대체): 레이더 놓친 에폭만 WiFi 점수, B(평균): 레이더가 있으면 레이더·WiFi 순위 평균, 없으면 WiFi
  최종 단계는 기존과 같은 고정 비율 배정(Deep 0.35, 비Deep 중 REM 0.28).

결과(2026-10-31, 6·7·8일차, 각 밤을 학습에 안 쓴 모델): 3밤 합산 κ 레이더만 0.166 -> 융합A 0.203 (정확도 0.466 -> 0.490, Deep F1 0.50 -> 0.56).
  대조C(놓친 에폭을 WiFi 없이 중간값으로)도 0.186이라, 이득의 상당 부분은 '사람을 놓친 레이더 값을 안 쓰는 것'에서 오고 WiFi 몫은 +0.017.
  밤별: 6일차 0.174 -> 0.375, 7일차 0.198 -> 0.104(하락), 8일차(놓친 비율 40%) 0.132 -> 0.208(대조 0.138, WiFi 몫 뚜렷).
  놓친 에폭 안에서만 보면 κ ≈ 0으로 WiFi 단독 단계 판정은 아직 못 함. WiFi REM AUC 0.29~0.43(뒤집혀 있어 불안정).
--save: 6·7·8일차 전부로 WiFi 모델 학습 -> models/wifi_stage_v1.joblib (predict_stage_from_sensor.py가 융합A에 사용)

사용법: python3 scripts/eval_radar_wifi_fusion.py [--save]
"""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import fit_deep_detector_v3 as V  # noqa: E402
import fit_stage_to_band as f  # noqa: E402
import fit_three_stage as T  # noqa: E402
import predict_stage_from_sensor as P  # noqa: E402
import rem_phase_features as R  # noqa: E402
import wifi_stage_features as W  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
NIGHTS = {"M01_night6": "sensor_three_stage_v1_3night.joblib", "M01_night7": "sensor_three_stage_v1_4night.joblib",
          "M01_night8": "sensor_three_stage_v1.joblib"}
WCOLS = ["var", "rawvar", "dvar", "shape", "rssi_m", "rssi_sd", "b_pow", "b_q", "h_pow", "pc1"]
DEEP_FRAC, REM_FRAC = 0.35, 0.28


def wifi_block(F):
    x = F[WCOLS].ffill().bfill().fillna(0)
    out = {}
    for w in (1, 5, 10, 20):
        for c in WCOLS:
            out[f"{c}_m{w}"] = x[c].rolling(w, min_periods=1, center=True).mean()
            if w > 1:
                out[f"{c}_s{w}"] = x[c].rolling(w, min_periods=2, center=True).std().fillna(0)
    return pd.DataFrame(out).rank(pct=True)


def assign(sd, sr):
    pred = V.assign(sd, DEEP_FRAC)
    nd = np.where(pred == 0)[0]
    pred[nd[np.argsort(-sr[nd])[:int(REM_FRAC * len(nd))]]] = 2
    return pred


def rank(x):
    return pd.Series(x).rank(pct=True).values


def main():
    D = {}
    PH = R.load_phase()
    for s, model in NIGHTS.items():
        ep, _ = P.table_from_mm(s, None, None)
        y = ep.stage.map(f.LAB).values
        ph = R.feats_at(ep.t.values, PH)  # 캐시(phase_feats.csv)는 에폭 표가 달라 길이가 어긋날 수 있어 같은 에폭으로 다시 계산
        _, pdp, prem = T.predict_three(joblib.load(os.path.join(ROOT, "models", model)), ep, ph)
        D[s] = {"y": y, "pres": ep.pres.values, "rd": pdp, "rr": prem, "X": wifi_block(W.cached(s))}
    tot = {k: ([], []) for k in ("레이더만", "WiFi만", "융합A(대체)", "융합B(평균)", "대조C(중립)")}
    lost = {k: ([], []) for k in tot}
    for te in NIGHTS:
        tr = [s for s in NIGHTS if s != te]
        ok = {s: ~np.isnan(D[s]["y"]) for s in NIGHTS}
        Xtr = pd.concat([D[s]["X"][ok[s]] for s in tr])
        yd = np.concatenate([D[s]["y"][ok[s]] == 1 for s in tr])
        mdl_d = LogisticRegression(C=0.01, max_iter=5000).fit(Xtr, yd)
        nd = [ok[s] & (D[s]["y"] != 1) for s in tr]
        mdl_r = LogisticRegression(C=0.01, max_iter=5000).fit(pd.concat([D[s]["X"][m] for s, m in zip(tr, nd)]),
                                                               np.concatenate([D[s]["y"][m] == 2 for s, m in zip(tr, nd)]))
        d = D[te]
        wd, wr = mdl_d.predict_proba(d["X"])[:, 1], mdl_r.predict_proba(d["X"])[:, 1]
        wr = pd.Series(wr).rolling(20, min_periods=1, center=True).mean().values
        gone = d["pres"] < 0.5
        rd, rr, wd_, wr_ = rank(d["rd"]), rank(d["rr"]), rank(wd), rank(wr)
        cand = {"레이더만": (rd, rr), "WiFi만": (wd_, wr_),
                "융합A(대체)": (np.where(gone, wd_, rd), np.where(gone, wr_, rr)),
                "융합B(평균)": (np.where(gone, wd_, (rd + wd_) / 2), np.where(gone, wr_, (rr + wr_) / 2)),
                # 대조: 놓친 에폭을 WiFi 없이 중간값(0.5)으로만 채움. 융합A 이득이 WiFi 덕인지 확인용
                "대조C(중립)": (np.where(gone, 0.5, rd), np.where(gone, 0.5, rr))}
        y, m = d["y"], ok[te]
        line = f"{te} (레이더 놓친 에폭 {gone[m].mean():.0%})"
        for k, (sd, sr) in cand.items():
            p = assign(sd, sr)
            tot[k][0].append(y[m]); tot[k][1].append(p[m])
            lost[k][0].append(y[m & gone]); lost[k][1].append(p[m & gone])
            line += f" | {k} κ {cohen_kappa_score(y[m].astype(int), p[m]):+.3f}"
        nm = m & (y != 1)
        line += f" || WiFi Deep AUC {roc_auc_score(y[m] == 1, wd[m]):.2f}, REM AUC {roc_auc_score(y[nm] == 2, wr[nm]):.2f}"
        print(line)
    print()
    for k in tot:
        y, p = np.concatenate(tot[k][0]).astype(int), np.concatenate(tot[k][1])
        yl, pl = np.concatenate(lost[k][0]).astype(int), np.concatenate(lost[k][1])
        print(f"합산 {k:<10} 3밤 κ {cohen_kappa_score(y, p):+.3f} 정확도 {accuracy_score(y, p):.3f} 매크로F1 {f1_score(y, p, average='macro'):.3f} "
              f"Deep F1 {f1_score(y == 1, p == 1):.2f} REM F1 {f1_score(y == 2, p == 2):.2f} | 레이더 놓친 에폭만 κ {cohen_kappa_score(yl, pl):+.3f} 정확도 {accuracy_score(yl, pl):.3f}")


def save():
    X, Y = [], []
    for s in NIGHTS:
        ep, _ = P.table_from_mm(s, None, None)
        y = ep.stage.map(f.LAB).values
        ok = ~np.isnan(y)
        X.append(wifi_block(W.cached(s))[ok])
        Y.append(y[ok])
    X, Y = pd.concat(X), np.concatenate(Y)
    nd = Y != 1
    out = os.path.join(ROOT, "models", "wifi_stage_v1.joblib")
    joblib.dump({"deep": LogisticRegression(C=0.01, max_iter=5000).fit(X, Y == 1),
                 "rem": LogisticRegression(C=0.01, max_iter=5000).fit(X[nd], Y[nd] == 2),
                 "cols": list(X.columns), "sessions": list(NIGHTS), "rem_smooth": 20,
                 "note": "레이더 재실<0.5 에폭만 이 점수로 대체(융합A). 6·7·8일차 합산 κ 0.166->0.203"}, out)
    print(f"저장: {out}")


if __name__ == "__main__":
    save() if "--save" in sys.argv else main()
