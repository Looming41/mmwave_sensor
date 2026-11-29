"""
수면 3단계 v2 모델 저장(대시보드 live_stage용). 16밤 전부로 학습.
  - 지문 지움(CORAL: 그 밤 공분산을 학습 밤 평균 공분산으로 정렬) + B+P 로지스틱(Deep C=1e-3, REM C=1e-2)
  - 워치 전이 점수(Apple Watch+PSG 31밤으로 학습한 움직임 모델)
  - wav2sleep 호흡 파형 점수(별도 프로세스 scripts/w2s_live.py)와 순위 평균(가중 W2S_W)
배정은 고정 비율(Deep 0.35, 비Deep 중 REM 0.28).
실행: python3 scripts/fit_stage_v2.py [w2s_weight]
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import defingerprint as DF  # noqa: E402
import eval_radar_wifi_fusion as FU  # noqa: E402
import stage_calib_v4 as V  # noqa: E402
import transfer_watch as TW  # noqa: E402

OUT = os.path.join(V.ROOT, "models", "sensor_stage_v2.joblib")


def coral_apply(X, ref_sq, lam=0.05):
    mu = X.mean(0)
    C = np.cov(X - mu, rowvar=False) + lam * np.eye(X.shape[1])
    return (X - mu) @ DF.msqrt(C, inv=True) @ ref_sq + mu


def scores(b, X, motion, hr, w2s_probs=None):
    """X: B+P 특징 DataFrame(b['cols'] 순서로 맞춤). 반환 (deep 점수, rem 점수) 순위 0~1."""
    Xa = X.reindex(columns=b["cols"]).fillna(0.5).values
    Z = coral_apply(Xa, b["ref_sq"])
    cd = FU.rank(b["deep"].predict_proba(Z)[:, 1])
    cr = FU.rank(V.smooth(b["rem"].predict_proba(Z)[:, 1], 20))
    Fw = TW.feats(motion, hr, len(Xa))[b["watch_cols"]]
    ed = FU.rank(b["watch_deep"].predict_proba(Fw)[:, 1])
    er = FU.rank(V.smooth(b["watch_rem"].predict_proba(Fw)[:, 1], 20))
    sd, sr = (cd + ed) / 2, (cr + er) / 2
    if w2s_probs is not None and len(w2s_probs) == len(sd):
        p = w2s_probs
        wd = FU.rank(p[:, 2])
        wr = FU.rank(V.smooth(p[:, 3] / (p[:, 1] + p[:, 3] + 1e-9), 5))
        a = b["w2s_w"]
        sd, sr = a * wd + (1 - a) * sd, a * wr + (1 - a) * sr
    return sd, sr


def main():
    w = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    D = V.load()
    N = V.NIGHTS
    cols = list(V.X(D, N[0], ["B", "P"]).columns)
    R = {s: V.X(D, s, ["B", "P"])[cols].fillna(0.5).values for s in N}
    ref = np.mean([np.cov(R[s], rowvar=False) for s in N], 0) + 0.05 * np.eye(len(cols))
    ref_sq = DF.msqrt(ref)
    Z = {s: coral_apply(R[s], ref_sq) for s in N}
    ok = {s: ~np.isnan(D[s]["y"]) for s in N}
    nd = {s: ok[s] & (D[s]["y"] != 1) for s in N}
    md = LogisticRegression(C=1e-3, max_iter=5000).fit(np.vstack([Z[s][ok[s]] for s in N]), np.concatenate([D[s]["y"][ok[s]] == 1 for s in N]))
    mr = LogisticRegression(C=1e-2, max_iter=5000).fit(np.vstack([Z[s][nd[s]] for s in N]), np.concatenate([D[s]["y"][nd[s]] == 2 for s in N]))
    W = TW.walch_nights()
    wcols = [c for c in W[0][1].columns if not c.startswith("h_")]
    emd, emr = TW.fit_ext(W, wcols)
    b = {"cols": cols, "ref_sq": ref_sq, "deep": md, "rem": mr, "watch_cols": wcols, "watch_deep": emd, "watch_rem": emr,
         "w2s_w": w, "nights": N, "note": "v2: CORAL 로지스틱 + 워치 전이 + wav2sleep(THX) 순위 평균, 고정 비율 배정"}
    joblib.dump(b, OUT)
    print("저장", OUT, "w2s 가중", w)


if __name__ == "__main__":
    main()
