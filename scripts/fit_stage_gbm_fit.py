"""
밴드에 맞춘 부스팅 3단계 모델(학습 밤 적합 우선). 레이더 내장값(B) + 원본 위상(P) + WiFi(W) 전부, Deep/REM 각각 부스팅.
8밤(2·4·5·6·7·9·10·11) 학습 후 같은 밤 적용 시 κ 0.856, 정확도 0.909 (외운 값. 새 밤 성능은 아침 비교로 확인).
같은 구조의 새 밤 검증(stage_calib_v2 BPWT-gbm)은 κ 0.12~0.15였음. 12일차(학습 전 새 밤): κ 0.135, 정확도 0.449.
12일차 추가 재학습 후 이전 8밤 모델은 models/sensor_stage_fit_gbm_v1_8night.joblib.
predict_stage_from_sensor.py --mode fit 으로 사용. 저장: models/sensor_stage_fit_gbm_v1.joblib

사용법: python3 scripts/fit_stage_gbm_fit.py
"""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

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
EXTRA = ["M01_night12", "M01_night13", "M01_night14", "M01_night15", "M01_night16", "M01_night17", "M01_night18", "M01_night19"]


def features(d):
    return pd.concat([d["B"], d["P"], d["W"]], axis=1)


def main():
    D = V2.load_all()
    N = V2.DEV + V2.TEST
    # 추가 밤: 12일차(재실 75%라 v1 학습 기준엔 미달이지만 밴드 적합 모델에는 포함)
    PH = R.load_phase()
    for s in EXTRA:
        ep, _ = P.table_from_mm(s, None, None)
        Wf = W.cached(s)
        D[s] = {"y": ep.stage.map(f.LAB).values, "B": L.big_features(ep).add_prefix("B_").reset_index(drop=True),
                "P": T.phase_block(R.feats_at(ep.t.values, PH)).reset_index(drop=True), "W": FU.wifi_block(Wf).reset_index(drop=True)}
    N = N + EXTRA
    ok = {s: ~np.isnan(D[s]["y"]) for s in N}
    gb = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, random_state=0)
    X = pd.concat([features(D[s])[ok[s]] for s in N])
    md = gb().fit(X, np.concatenate([D[s]["y"][ok[s]] == 1 for s in N]))
    nd = {s: ok[s] & (D[s]["y"] != 1) for s in N}
    mr = gb().fit(pd.concat([features(D[s])[nd[s]] for s in N]), np.concatenate([D[s]["y"][nd[s]] == 2 for s in N]))
    out = os.path.join(ROOT, "models", "sensor_stage_fit_gbm_v1.joblib")
    joblib.dump({"deep": md, "rem": mr, "cols": list(X.columns), "w_cols": list(D[N[0]]["W"].columns), "sessions": N,
                 "rem_smooth": 20, "note": "밴드 적합(외운 값). 처음 보는 12일차에서는 κ 0.135"}, out)
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
