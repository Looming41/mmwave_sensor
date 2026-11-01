"""
REM 후보 특징: 원본 위상(10Hz, data/processed/phase_log.csv)에서 30초 에폭마다 호흡 불규칙성·심박대역 변동·미세 움직임을 뽑는다.
REM은 호흡 간격/진폭이 불규칙하고 몸은 조용하다는 수면 생리 지식을 센서 신호로 옮긴 것.
에폭은 fit_stage_to_band.epoch_table과 같은 시각(t, 중앙)에 맞추고, 창은 중앙 기준 60초.
결과는 data/own/<세션>/phase_feats.csv 로 캐시.

사용법: python3 scripts/rem_phase_features.py M01_night2 M01_night4 M01_night5   (특징 생성 + 밤별 REM-vs-Light AUC 출력)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
import fit_stage_to_band as f  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
PHASE = os.path.join(ROOT, "data", "processed", "phase_log.csv")
FS = 10.0
HALF = 30.0  # 창 반폭(초)


def _sos(lo, hi):
    return butter(3, [lo, hi], btype="band", fs=FS, output="sos")


SOS_B, SOS_H = _sos(0.1, 0.6), _sos(0.8, 2.0)


def spec_entropy(x, lo, hi):
    x = (x - x.mean()) * np.hanning(len(x))
    p = np.abs(np.fft.rfft(x, 2048)) ** 2
    fr = np.fft.rfftfreq(2048, 1 / FS)
    p = p[(fr >= lo) & (fr <= hi)]
    p = p / (p.sum() + 1e-12)
    return float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))


def window_feats(tot, br, ht):
    out = {"ph_valid": float(np.mean(np.abs(tot) > 1e-6))}
    if out["ph_valid"] < 0.7 or len(br) < 0.8 * 2 * HALF * FS:
        return out
    b = sosfiltfilt(SOS_B, br - br.mean())
    h = sosfiltfilt(SOS_H, ht - ht.mean())
    amp = b.std()
    pk, _ = find_peaks(b, distance=int(1.5 * FS), prominence=0.3 * amp)
    tr, _ = find_peaks(-b, distance=int(1.5 * FS), prominence=0.3 * amp)
    out["b_amp"] = amp
    out["b_sent"] = spec_entropy(b, 0.1, 0.6)
    ac = np.correlate(b, b, "full")[len(b) - 1:]
    ac = ac / (ac[0] + 1e-12)
    out["b_acpk"] = float(ac[int(2 * FS):int(10 * FS)].max())  # 호흡 주기 규칙성
    if len(pk) >= 4:
        iv = np.diff(pk) / FS
        out["b_rate"] = 60 / iv.mean()
        out["b_ivcv"] = iv.std() / iv.mean()
        out["b_ivrmssd"] = float(np.sqrt(np.mean(np.diff(iv) ** 2))) if len(iv) > 2 else np.nan
        hts = b[pk]
        out["b_ampcv"] = hts.std() / (np.abs(hts).mean() + 1e-12)
    if len(tr) >= 4 and len(pk) >= 4:
        out["b_trcv"] = b[tr].std() / (np.abs(b[tr]).mean() + 1e-12)
    out["h_pow"] = float(np.log(h.var() + 1e-12))
    out["h_sent"] = spec_entropy(h, 0.8, 2.0)
    out["h_rel"] = float(np.log(h.var() + 1e-12) - np.log(b.var() + 1e-12))
    d = np.diff(tot)
    out["mv_hf"] = float(np.log(np.mean(d ** 2) + 1e-12))
    out["mv_p95"] = float(np.log(np.percentile(np.abs(d), 95) + 1e-12))
    # 5초 조각별 호흡 진폭의 흔들림(짧은 불규칙)
    seg = b[: len(b) // 50 * 50].reshape(-1, 50).std(1)
    out["b_segcv"] = seg.std() / (seg.mean() + 1e-12)
    return out


def build(session, ph):
    ep = f.epoch_table(session)
    ep = ep[ep.stage.isin(f.LAB)].reset_index(drop=True)
    F = feats_at(ep.t.values, ph)
    F["stage"] = ep.stage.values
    return F


def feats_at(times, ph):
    """에폭 중앙 시각 배열마다 위상 특징 한 행."""
    t = ph.t_pc.values
    rows = []
    for c in times:
        a, z = np.searchsorted(t, c - HALF), np.searchsorted(t, c + HALF)
        if z - a < 10:
            rows.append({"ph_valid": 0.0})
            continue
        rows.append(window_feats(ph.total_phase.values[a:z], ph.breath_phase.values[a:z], ph.heart_phase.values[a:z]))
    F = pd.DataFrame(rows)
    F["t"] = times
    return F


def load_phase():
    ph = pd.read_csv(PHASE, on_bad_lines="skip")
    for c in ph.columns:
        ph[c] = pd.to_numeric(ph[c], errors="coerce")
    return ph.dropna().sort_values("t_pc").reset_index(drop=True)


def cached(session, ph=None):
    p = os.path.join(ROOT, "data", "own", session, "phase_feats.csv")
    if os.path.exists(p):
        return pd.read_csv(p)
    F = build(session, load_phase() if ph is None else ph)
    F.to_csv(p, index=False)
    return F


def main():
    ses = sys.argv[1:] or ["M01_night2", "M01_night4", "M01_night5"]
    ph = load_phase()
    FS_ = {s: cached(s, ph) for s in ses}
    cols = [c for c in FS_[ses[0]].columns if c not in ("t", "stage")]
    print("REM vs Light AUC (원값 / 밤 안 순위, 10에폭=5분 평균)")
    print("특징".ljust(12) + "".join(s[-6:].rjust(9) for s in ses))
    for c in cols:
        line = c.ljust(12)
        for s in ses:
            F = FS_[s]
            x = F[c].rolling(10, min_periods=3, center=True).mean()
            m = F.stage.isin(["Light", "REM"]) & x.notna()
            line += f"{roc_auc_score(F.stage[m] == 'REM', x[m]):9.3f}" if m.sum() > 50 else "      nan"
        print(line)


if __name__ == "__main__":
    main()
