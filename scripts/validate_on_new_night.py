"""
다른 밤으로 검증: 첫 밤(M01_night1)으로 맞춘 센서 보정(심박 편향, 수면단계 GBM)을 새 밤 데이터에 '그대로' 적용하고
밴드 단계와의 일치도를 계산한다. 새 밤으로 다시 학습하지 않는다(이게 진짜 일반화 시험).
준비: 새 밤의 밴드 화면 캡처 2장(심박, 수면)을 digitize_band_charts.py로 data/own/<세션>/ref/ 에 변환해 둘 것.

사용법: python3 scripts/validate_on_new_night.py --session M01_night2 [--model-session M01_night1]
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score

sys.path.insert(0, os.path.dirname(__file__))
from analyze_night_vs_band import kappa_ci  # noqa: E402
from calibrate_hr_gate import build  # noqa: E402
from calibrate_sleep_sensor import INV, LAB, stage_features  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--model-session", default="M01_night1")
    a = ap.parse_args()
    cal = json.load(open(os.path.join(ROOT, "monitor", f"sensor_calibration_{a.model_session}.json")))
    bias = cal["hr"]["bias"]
    bundle = joblib.load(os.path.join(ROOT, "models", f"sensor_stage_gbm_{a.model_session}.joblib"))
    ep = build(a.session)
    ep = ep[ep.stage.isin(LAB)].reset_index(drop=True)
    _, F_mv, _ = stage_features(ep, bias)
    pred = bundle["model"].predict(F_mv[bundle["features"]])
    y = ep.stage.map(LAB).values
    sl = slice(19, None)
    y, pred = y[sl], pred[sl]
    rng = np.random.default_rng(0)
    k = cohen_kappa_score(y, pred)
    lo, hi = kappa_ci(y, pred, rng)
    print(f"[{a.session}] 모델: {a.model_session}에서 학습(재학습 없음) | 평가 에폭 {len(y)}개")
    print(f"밴드 단계 분포: {dict(pd.Series(INV[y]).value_counts())} | 가장 흔한 단계 정확도 {np.bincount(y).max() / len(y):.3f}")
    print(f"수면 3단계: 정확도 {accuracy_score(y, pred):.3f} | κ {k:+.3f} (95% {lo:+.2f}~{hi:+.2f}) | 예측분포 {dict(pd.Series(INV[pred]).value_counts())}")
    # 심박 편향 보정 점검
    g = (ep.hr.notna() & (ep.n_jump <= 3) & ~ep.stuck)
    d = (ep.hr - ep.band_hr)[g]
    print(f"심박(게이트 통과 {g.mean():.0%}): 보정 전 편향 {d.mean():+.1f}, 첫 밤 보정값 {bias:+.1f} 적용 후 MAE {np.abs(d - bias).mean():.1f} (보정 전 {np.abs(d).mean():.1f}), "
          f"상관 {ep.hr[g].corr(ep.band_hr[g]):+.2f}")


if __name__ == "__main__":
    main()
