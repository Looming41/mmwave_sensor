"""
밴드 단계에 맞춘 센서 보정 모델 v2: '깊은 수면 검출기' (+ REM은 Light와 구분 불가로 판단해 분리 예측하지 않음).
근거(세 밤 패턴 분석): 깊은 수면에서 센서의 '거리 흔들림'이 긴 시간 척도(20~40분)에서 일관되게 작다(AUC 0.63~0.86, 세 밤 모두).
  재실/유효 비율은 밤마다 방향이 달라 제외, REM vs Light는 세 밤에서 일관된 특징이 없음.
방법: 밤 안에서의 백분위 순위로 정규화한 거리 흔들림 특징 3개 -> 로지스틱 회귀(깊은 수면 확률)
      -> '깊은 수면 비율'(학습 밤 평균)만큼 상위 에폭을 Deep, 나머지는 Light(+REM)로 분류(분위수 맞춤)
평가: 한 밤씩 빼서(leave-one-night-out) 다른 밤에 적용. 우연 기준은 라벨 순환 이동 귀무분포.
주의: 특징 선택에 세 밤을 모두 봤으므로 약간 낙관적. 새 밤(5일차 이후)으로 반드시 재검증. 후향(밤 전체 순위) 분석용.

사용법: python3 scripts/fit_deep_detector.py [--sessions M01_night1 M01_night2 M01_night4]
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
import fit_stage_to_band as f  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
COLS = ["dstd_c80", "dstd_max40", "drange_c40"]


def deep_features(ep):
    b = ep[["dstd", "drange"]].fillna(0)
    out = {"dstd_c80": b.dstd.rolling(80, min_periods=1, center=True).mean(),
           "dstd_max40": b.dstd.rolling(40, min_periods=1, center=True).max(),
           "drange_c40": b.drange.rolling(40, min_periods=1, center=True).mean()}
    return pd.DataFrame(out).rank(pct=True)[COLS]  # 밤 안 백분위(밤/설치/사람 기준 제거)


def assign(p_deep, deep_frac):
    pred = np.zeros(len(p_deep), int)  # 0=Light(+REM)
    pred[np.argsort(-p_deep)[:int(deep_frac * len(p_deep))]] = 1
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", default=["M01_night1", "M01_night2", "M01_night4"])
    a = ap.parse_args()
    D = {}
    for s in a.sessions:
        ep = f.epoch_table(s)
        ep = ep[ep.stage.isin(f.LAB)].reset_index(drop=True)
        D[s] = (ep, ep.stage.map(f.LAB).values)
    rng = np.random.default_rng(0)
    ys, ps, aucs = [], [], []
    print("한 밤씩 빼서 검증 (재학습 없음)")
    for te in a.sessions:
        tr = [s for s in a.sessions if s != te]
        Xtr = pd.concat([deep_features(D[s][0]) for s in tr])
        ytr = np.concatenate([D[s][1] for s in tr])
        m = LogisticRegression(C=0.3, max_iter=3000).fit(Xtr, ytr == 1)
        pdp = m.predict_proba(deep_features(D[te][0]))[:, 1]
        frac = float(np.mean(ytr == 1))
        pred = assign(pdp, frac)
        y = D[te][1]
        k = cohen_kappa_score(y, pred)
        lo, hi = f.kappa_ci(y, pred, rng)
        nul = f.kappa_null(y, pred, rng)
        pv = (np.sum(nul >= k) + 1) / (len(nul) + 1)
        auc = roc_auc_score(y == 1, pdp)
        print(f"  {te}: 깊은수면 AUC {auc:.3f} | 3단계 κ {k:+.3f} (95% {lo:+.2f}~{hi:+.2f}, 우연 기준 p={pv:.3f}) | 정확도 {accuracy_score(y, pred):.3f} | Deep 비율 학습 {frac:.2f} / 실제 {np.mean(y == 1):.2f}")
        ys.append(y); ps.append(pred); aucs.append(auc)
    y, p = np.concatenate(ys), np.concatenate(ps)
    print(f"합산: 3단계 κ {cohen_kappa_score(y, p):+.3f} | 정확도 {accuracy_score(y, p):.3f} | Deep-vs-나머지 κ {cohen_kappa_score(y == 1, p == 1):+.3f} | 평균 AUC {np.mean(aucs):.3f}")
    Xall = pd.concat([deep_features(D[s][0]) for s in a.sessions])
    yall = np.concatenate([D[s][1] for s in a.sessions])
    model = LogisticRegression(C=0.3, max_iter=3000).fit(Xall, yall == 1)
    bundle = {"model": model, "cols": COLS, "deep_frac": float(np.mean(yall == 1)), "sessions": a.sessions,
              "weights": dict(zip(COLS, model.coef_[0].round(3))), "note": "후향(오프라인). REM은 예측하지 않음(Light에 포함). 새 밤으로 재검증 필요."}
    joblib.dump(bundle, os.path.join(ROOT, "models", "sensor_deep_detector.joblib"))
    print(f"\n저장: models/sensor_deep_detector.joblib | 가중치 {bundle['weights']} | Deep 비율 {bundle['deep_frac']:.2f}")


if __name__ == "__main__":
    main()
