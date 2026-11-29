"""
밤샘 측정 중 실시간 수면단계(대시보드용). 지금까지 기록된 그 밤 데이터 전체에 3단계 모델 v1을 다시 적용하고 마지막 에폭을 현재 단계로 쓴다.
WiFi 통합: CSI 보드가 30초마다 남기는 에폭 요약(data/processed/wifi_epoch_log.csv)의 움직임 지수가 그 밤 중앙값의 MOVE_RATIO배를 넘으면
  '뒤척임'으로 보고 Deep/REM 대신 Light로 둔다(움직이는 동안 깊은 잠/REM일 수 없다는 수면 생리 규칙). 레이더 재실이 없으면 '이탈'.
주의: 모델 특징은 밤 전체 순위 기준이라 밤 초반 값은 흔들리고, 아침에 predict_stage_from_sensor.py로 다시 계산한 값이 최종이다.
  WiFi 규칙의 임계값(1.5배)은 밴드 대조 전의 가정값이다.

사용법(오프라인 점검): python3 scripts/live_stage.py --session M01_night5
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import fit_three_stage as T  # noqa: E402
import fit_stage_to_band as f  # noqa: E402
import rem_phase_features as R  # noqa: E402
import stage_opt_lib as SL  # noqa: E402
from analyze_night_vs_band import EPOCH  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
WIFI_EPOCH_LOG = os.path.join(ROOT, "data", "processed", "wifi_epoch_log.csv")
MOVE_RATIO = 1.5
NIGHT_MIN = 480  # 밤 경과 비율(frac)을 계산할 때 가정하는 밤 길이(분)
# 입면 추정: 재실 90% 이상이고 거리 튐(2cm 넘는 변화) 1회 이하인 에폭이 3분(6에폭) 중 70% 이상인 첫 구간.
# 4밤 밴드 입면 대비 오차 +4/+81/+7/-2분(2일차만 크게 늦음). 입면 전 구간을 넣으면 순위 특징이 틀어져 κ가 0.26 -> 0.06으로 떨어짐.
ONSET_JUMP, ONSET_W, ONSET_FR = 1, 6, 0.7
_bundle = None
_hr = None
_v2 = None
V2_PATH = os.path.join(ROOT, "models", "sensor_stage_v2.joblib")
W2S_PY = os.path.expanduser("~/venvs/w2s/bin/python")


def w2s_probs(session, t0, n, ph):
    """wav2sleep 호흡 파형 확률 [n,4](하위 프로세스, 실패하면 None). ph: 이미 읽은 위상 로그."""
    import subprocess
    out = os.path.join(ROOT, "data", "own", session, "w2s_live.npy")
    tb = os.path.join(ROOT, "data", "own", session, "w2s_breath.npy")
    try:
        np.save(tb, np.vstack([ph.t_pc.values, ph.breath_phase.values]))
        subprocess.run([W2S_PY, os.path.join(os.path.dirname(__file__), "w2s_live.py"), str(t0), str(n), out, tb],
                       check=True, capture_output=True, timeout=50)
        p = np.load(out)
        return p if len(p) == n else None
    except Exception:
        return None


def v2_stage(session, ep, F, ph):
    """v2(지문 지움 로지스틱 + 워치 전이 + wav2sleep) 점수와 0/1/2 예측. 모델 없으면 None."""
    global _v2
    if _v2 is None:
        if not os.path.exists(V2_PATH):
            return None
        _v2 = joblib.load(V2_PATH)
    import eval_radar_wifi_fusion as FU
    import fit_stage_v2 as S2
    X = pd.concat([SL.big_features(ep).add_prefix("B_"), T.phase_block(F)], axis=1).reset_index(drop=True)
    mot = F["mv_p95"].values if "mv_p95" in F else np.full(len(ep), np.nan)
    mot = np.where(np.isnan(mot), ep.dstd.values, mot)
    hr = np.where(ep.hr.values > 0, ep.hr.values, np.nan)
    pw = w2s_probs(session, float(ep.t.values[0]), len(ep), ph)
    sd, sr = S2.scores(_v2, X, mot, hr, pw)
    return FU.assign(sd, sr), sd, sr, pw is not None


def hr_estimate(min_since, p_deep, p_rem):
    """수면 중 심박 추정(scripts/fit_hr_from_stage.py, 7밤 한 밤 빼기 MAE 3.8, 밤 안 상관 +0.37). 맥박 직접 측정값 아님."""
    global _hr
    if _hr is None:
        _hr = joblib.load(os.path.join(ROOT, "models", "hr_from_stage_v1.joblib"))
    pd_s = pd.Series(p_deep).rolling(_hr["p_deep_smooth"], min_periods=1, center=True).mean().values
    X = (np.column_stack([min_since, pd_s, p_rem]) - _hr["mu"]) / _hr["sd"]
    return _hr["model"].predict(X)


def _mm(session):
    mm = pd.read_csv(os.path.join(ROOT, "data", "own", session, "mmwave.csv"), on_bad_lines="skip")
    mm = mm[~mm.updated_at.astype(str).str.startswith("ERR")].copy()
    for c in ("t_pc", "heart_rate", "breath_rate", "distance_cm", "presence"):
        mm[c] = pd.to_numeric(mm[c], errors="coerce")
    return mm.dropna(subset=["t_pc"]).sort_values("t_pc").reset_index(drop=True)


def _phase(t0):
    ph = pd.read_csv(R.PHASE, on_bad_lines="skip")
    for c in ph.columns:
        ph[c] = pd.to_numeric(ph[c], errors="coerce")
    ph = ph.dropna()
    return ph[ph.t_pc >= t0 - 60].sort_values("t_pc").reset_index(drop=True)


def wifi_epochs(t0, t1):
    if not os.path.exists(WIFI_EPOCH_LOG):
        return None
    w = pd.read_csv(WIFI_EPOCH_LOG, on_bad_lines="skip")
    w = w[(w.t >= t0) & (w.t <= t1 + EPOCH)]
    return w if len(w) else None


def stage_session(session, t_end=None):
    """그 밤 처음부터 t_end(기본: 기록 끝)까지 30초 에폭별 단계. 반환 DataFrame[t, stage, p_deep, p_rem, pres, wifi_motion, moving].
    stage: Light/Deep/REM, 입면 전, 입면 직후(모델 적용 전 10분), 이탈(레이더 재실 없음)."""
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(os.path.join(ROOT, "models", "sensor_three_stage_v1.joblib"))
    mm = _mm(session)
    if t_end is not None:
        mm = mm[mm.t_pc <= t_end]
    if len(mm) < 2 or mm.t_pc.iloc[-1] - mm.t_pc.iloc[0] < 20 * 60:
        return None  # 20분 미만이면 아직 판단 안 함
    st = pd.DataFrame({"t": [mm.t_pc.iloc[0], mm.t_pc.iloc[-1]], "stage": ["Light", "Light"]})
    orig = f.load
    f.load = lambda s: (mm, st, None)
    try:
        ep = f.epoch_table(session)
    finally:
        f.load = orig
    calm = ((ep.pres > 0.9) & (ep.njump <= ONSET_JUMP)).astype(int).rolling(ONSET_W).sum().values >= ONSET_W * ONSET_FR
    if not calm.any():
        return pd.DataFrame({"t": ep.t.values, "stage": "입면 전", "p_deep": np.nan, "p_rem": np.nan,
                             "pres": ep.pres.values, "wifi_motion": np.nan, "moving": False})
    on = max(int(np.argmax(calm)) - ONSET_W + 1, 0)
    pre = ep.iloc[:on]
    ep = ep.iloc[on:].reset_index(drop=True)
    if len(ep) < 20:
        return pd.DataFrame({"t": np.r_[pre.t.values, ep.t.values], "stage": "입면 직후", "p_deep": np.nan, "p_rem": np.nan,
                             "pres": np.r_[pre.pres.values, ep.pres.values], "wifi_motion": np.nan, "moving": False})
    ep["min_since"] = (ep.t - ep.t.iloc[0]) / 60
    ep["frac"] = (ep.min_since / max(NIGHT_MIN, ep.min_since.iloc[-1])).clip(0, 1)
    PHL = _phase(ep.t.iloc[0])
    F = R.feats_at(ep.t.values, PHL)
    pred, pdp, prem = T.predict_three(_bundle, ep, F)
    model_tag = "v1"
    try:
        r2 = v2_stage(session, ep, F, PHL)
        if r2 is not None:
            pred, model_tag = r2[0], ("v2+w2s" if r2[3] else "v2")
    except Exception:
        pass  # v2 실패 시 v1 유지
    out = pd.DataFrame({"t": ep.t.values, "stage": f.INV[pred], "p_deep": pdp, "p_rem": prem, "model": model_tag,
                        "pres": ep.pres.values, "wifi_motion": np.nan, "moving": False,
                        "hr_est": hr_estimate(ep.min_since.values, pdp, prem)})
    w = wifi_epochs(ep.t.iloc[0] - EPOCH, ep.t.iloc[-1])
    if w is not None:
        k = np.searchsorted(w.t.values, out.t.values).clip(0, len(w) - 1)
        near = np.abs(w.t.values[k] - out.t.values) <= EPOCH
        out.loc[near, "wifi_motion"] = w.motion.values[k][near]
        valid = out.wifi_motion.dropna()
        if len(valid) >= 20:
            out["moving"] = out.wifi_motion > valid.median() * MOVE_RATIO
            out.loc[out.moving & out.stage.isin(["Deep", "REM"]), "stage"] = "Light"
    out.loc[out.pres < 0.5, "stage"] = "이탈"
    head = pd.DataFrame({"t": pre.t.values, "stage": "입면 전", "p_deep": np.nan, "p_rem": np.nan,
                         "pres": pre.pres.values, "wifi_motion": np.nan, "moving": False})
    return pd.concat([head, out], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    a = ap.parse_args()
    out = stage_session(a.session)
    mins = out.stage.value_counts() * EPOCH / 60
    print(f"{len(out)}개 에폭, 단계별 분: {mins.round(0).astype(int).to_dict()}, WiFi 에폭 {out.wifi_motion.notna().sum()}, 뒤척임 {int(out.moving.sum())}")
    ref = os.path.join(ROOT, "data", "own", a.session, "ref", "band_stage_digitized.csv")
    if os.path.exists(ref):
        st = pd.read_csv(ref)
        k = np.searchsorted(st.t.values, out.t.values).clip(0, len(st) - 1)
        ok = (out.t.values >= st.t.iloc[0]) & (out.t.values <= st.t.iloc[-1]) & out.stage.isin(["Light", "Deep", "REM"]).values
        from sklearn.metrics import cohen_kappa_score
        print(f"밴드 대비 κ (전체 밤 기준 실시간 계산) {cohen_kappa_score(st.stage.values[k][ok], out.stage.values[ok]):+.3f}")


if __name__ == "__main__":
    main()
