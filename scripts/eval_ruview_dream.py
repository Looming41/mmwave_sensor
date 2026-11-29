"""
RuView dream-stage 규칙(v2/crates/wifi-densepose-wasm-edge/src/exo_dream_stage.rs, '검증 안 됨' 표시된 휴리스틱)을
파이썬으로 그대로 옮겨 우리 16밤(밴드 정답)에 적용. 학습 없음 -> 모든 밤이 처음 보는 밤.
입력(1 Hz 프레임): 레이더 호흡수, 심박수, 움직임, 위상(total_phase), 재실.
움직임 단위: 원래는 CSI 움직임 에너지. 레이더와 단위가 달라 두 가지로 넣음
  rank  밤 안 순위(0~1) - 임계값 0.15/0.5가 분위로 작동
  raw   거리 변화량(cm/s)을 그대로
30초 에폭은 프레임 다수결. Awake 예측은 Light로 간주(밴드 Wake 제외 평가)한 값과 그대로 오답 처리한 값 둘 다.
실행: python3 scripts/eval_ruview_dream.py
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import live_stage as LS  # noqa: E402
import predict_stage_from_sensor as P  # noqa: E402
import rem_phase_features as R  # noqa: E402
import stage_calib_v4 as V  # noqa: E402

BH, HH, PB = 64, 64, 128
MOTION_ALPHA, WARMUP, LOW, HIGH = 0.1, 40, 0.15, 0.5
CV_VREG, CV_MREG, HRV_HI, HRV_LO, MICRO, HYST = 0.08, 0.20, 8.0, 2.0, 0.05, 10
AWAKE, LIGHT, DEEP, REM = 0, 1, 2, 3


def classify(m, cv, hrv, micro, pres):
    if pres == 0 or m > HIGH:
        return AWAKE
    if m > LOW and cv > CV_MREG:
        return AWAKE
    if m <= LOW:
        if cv < CV_VREG and hrv < HRV_LO:
            return DEEP
        if hrv > HRV_HI and micro > MICRO:
            return REM
        return LIGHT
    return LIGHT if cv < CV_MREG else AWAKE


def run(br, hr, mo, ph, pr):
    n = len(br)
    out = np.full(n, -1)
    ema, cur, cand, cc = None, AWAKE, AWAKE, 0
    for i in range(n):
        b = br[max(0, i - BH + 1):i + 1]
        h = hr[max(0, i - HH + 1):i + 1]
        p = ph[max(0, i - PB + 1):i + 1]
        ema = mo[i] if ema is None else MOTION_ALPHA * mo[i] + (1 - MOTION_ALPHA) * ema
        cv = 1.0 if len(b) < 4 or b.mean() < 1 else b.std() / b.mean()
        hrv = 0.0 if len(h) < 4 else h.var()
        micro = 0.0 if len(p) < 2 else np.mean(np.diff(p) ** 2)
        if i + 1 < WARMUP:
            continue
        st = classify(ema, cv, hrv, micro, pr[i])
        if st == cand:
            cc += 1
        else:
            cand, cc = st, 1
        if cc >= HYST and cand != cur:
            cur = cand
        out[i] = cur
    return out


def main():
    D = V.load()
    PH = R.load_phase()
    res = {k: ([], []) for k in ("rank", "raw")}
    dist = {k: np.zeros(4) for k in res}
    for s in V.NIGHTS:
        ep, _ = P.table_from_mm(s, None, None)
        mm = LS._mm(s)
        t0, t1 = ep.t.values[0], ep.t.values[-1] + 30
        tt = np.arange(t0, t1, 1.0)
        f = lambda c: np.interp(tt, mm.t_pc.values, mm[c].values)  # noqa: E731
        br, hr, dist_cm, pr = f("breath_rate"), f("heart_rate"), f("distance_cm"), (f("presence") >= 0.5).astype(int)
        ph = np.interp(tt, PH.t_pc.values, PH.total_phase.values)
        mv = np.abs(np.gradient(dist_cm))
        mv_rank = pd.Series(pd.Series(mv).rolling(5, min_periods=1).mean()).rank(pct=True).values
        y = D[s]["y"]
        k = np.minimum(((tt - t0) // 30).astype(int), len(y) - 1)
        line = f"{s:<12}"
        for name, mo in (("rank", mv_rank), ("raw", mv)):
            fr = run(br, hr, mo, ph, pr)
            pred = np.full(len(y), -1)
            for e in range(len(y)):
                v = fr[k == e]
                v = v[v >= 0]
                if len(v):
                    pred[e] = np.bincount(v, minlength=4).argmax()
            dist[name] += np.bincount(pred[pred >= 0], minlength=4)
            m = ~np.isnan(y) & (pred >= 0)
            # 우리 라벨 0 Light,1 Deep,2 REM / RuView 0 Awake,1 Light,2 Deep,3 REM -> Awake는 Light로
            pm = np.array([0, 0, 1, 2])[pred[m]]
            res[name][0].append(y[m].astype(int))
            res[name][1].append(pm)
            line += f" | {name} κ {cohen_kappa_score(y[m].astype(int), pm):+.3f} 정확도 {accuracy_score(y[m], pm):.0%}"
        print(line, flush=True)
    print()
    for name, (ys, ps) in res.items():
        a, b = np.concatenate(ys), np.concatenate(ps)
        per = [cohen_kappa_score(u, w) for u, w in zip(ys, ps)]
        d = dist[name] / dist[name].sum()
        print(f"RuView 규칙(움직임 {name}): 합산 κ {cohen_kappa_score(a, b):+.3f} 밤평균 {np.mean(per):+.3f} (최저 {min(per):+.3f}) "
              f"정확도 {accuracy_score(a, b):.3f} Deep F1 {f1_score(a == 1, b == 1):.2f} REM F1 {f1_score(a == 2, b == 2):.2f} "
              f"| 예측 비율 Awake {d[0]:.0%} Light {d[1]:.0%} Deep {d[2]:.0%} REM {d[3]:.0%}")


if __name__ == "__main__":
    main()
