"""
심박 보정 v2: 센서 원본 위상(total/breath/heart_phase, ~10Hz)에서 직접 심박을 추출하고 밴드 곡선에 맞춰 보정한다.
  A. 호흡 배음 제거 + 스펙트럼 피크 + Viterbi 추적(시간 연속성)
  B. 스펙트럼 특징 -> 밴드 심박 회귀(한 밤 학습 -> 다른 밤 평가)
  C. 시간/수면단계 사전지식(밤 경과 시간, 깊은 수면 확률) + 센서 측정 결합
평가: 한 밤 학습 -> 다른 밤(2일차<->4일차) 평가, 에폭 단위와 5분 구간 단위의 상관/MAE.
주의: 밴드 곡선(앱 그래프를 디지털화)이 참고 기준. 디지털화 값은 앱 일평균보다 약 8~10 BPM 높게 읽힘(절대값은 불확실, 변화/추세 위주로 평가).

사용법: python3 scripts/hr_calibration_v2.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.dirname(__file__))
import stage_opt_lib as L  # noqa: E402
from analyze_night_vs_band import load  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FS = 10.0
GRID = np.arange(45, 121)  # BPM


def read_phase():
    ph = pd.read_csv(os.path.join(ROOT, "data", "processed", "phase_log.csv"), on_bad_lines="skip")
    for c in ph.columns:
        ph[c] = pd.to_numeric(ph[c], errors="coerce")
    return ph.dropna().sort_values("t_pc").reset_index(drop=True)


def bp(x, lo, hi, order=3):
    return sosfiltfilt(butter(order, [lo, hi], btype="band", fs=FS, output="sos"), x)


def heart_spectrum(win, rr_hz, nfft=4096):
    """win: 60초 창의 total/breath/heart 위상. 호흡 배음(2~4배 +-0.08Hz)을 지운 심박 스펙트럼(GRID BPM 격자)과 지표."""
    out = []
    for col in ("heart_phase", "total_phase"):
        x = win[col].values.astype(float)
        x = bp(x - np.polyval(np.polyfit(np.arange(len(x)), x, 2), np.arange(len(x))), 0.7, 2.3)
        p = np.abs(np.fft.rfft(x * np.hanning(len(x)), nfft)) ** 2
        f = np.fft.rfftfreq(nfft, 1 / FS)
        for k in (2, 3, 4):
            p[np.abs(f - k * rr_hz) < 0.08] *= 0.05
        sp = np.interp(GRID / 60.0, f, p)
        out.append(sp / (sp.sum() + 1e-12))
    return out  # [heart_phase 스펙트럼, total_phase 스펙트럼]


def build_night(session, ph):
    mm, st, hr = load(session)
    ep = L.f.epoch_table(session)
    t = ph.t_pc.values
    rows, specs = [], []
    for c in ep.t.values:
        a, b = np.searchsorted(t, c - 30), np.searchsorted(t, c + 30)
        w = ph.iloc[a:b]
        if len(w) < 480 or w.total_phase.abs().max() < 1e-6:
            specs.append(None)
            rows.append({"ok": False})
            continue
        bpw = bp(w.breath_phase.values - w.breath_phase.values.mean(), 0.1, 0.5)
        f = np.fft.rfftfreq(4096, 1 / FS)
        pb = np.abs(np.fft.rfft(bpw * np.hanning(len(bpw)), 4096)) ** 2
        m = (f >= 0.1) & (f <= 0.5)
        rr_hz = f[m][np.argmax(pb[m])]
        sh, stt = heart_spectrum(w, rr_hz)
        specs.append((sh, stt))
        d = np.abs(np.diff(w.total_phase.values))
        rows.append({"ok": True, "rr_hz": rr_hz, "motion": d.mean(), "hsd": w.heart_phase.std(),
                     "snr_h": sh.max() / (np.median(sh) + 1e-12), "snr_t": stt.max() / (np.median(stt) + 1e-12)})
    E = pd.DataFrame(rows)
    E["t"] = ep.t.values
    E["band"] = np.interp(E.t, hr.t, hr.hr, left=np.nan, right=np.nan)
    E["min_since"] = ep.min_since.values
    E["frac"] = ep.frac.values
    E["stage"] = ep.stage.values
    return E, specs


def viterbi_track(S, ok, max_jump=3, pen=0.6):
    """S: (T, K) 스펙트럼, ok: 유효 창. 창 사이 심박 변화를 max_jump BPM 안으로 제한하고 점프 벌점 pen."""
    T, K = S.shape
    logE = np.log(S + 1e-6)
    logE[~ok] = 0
    dp = np.zeros((T, K))
    bp_ = np.zeros((T, K), int)
    dp[0] = logE[0]
    for i in range(1, T):
        for k in range(K):
            lo, hi = max(0, k - max_jump), min(K, k + max_jump + 1)
            cand = dp[i - 1, lo:hi] - pen * np.abs(np.arange(lo, hi) - k) / max_jump
            j = lo + int(np.argmax(cand))
            dp[i, k] = cand.max() + logE[i, k]
            bp_[i, k] = j
    path = [int(np.argmax(dp[-1]))]
    for i in range(T - 1, 0, -1):
        path.append(bp_[i, path[-1]])
    return GRID[path[::-1]]


def metrics(name, est, band, t, per_block=True):
    m = ~(np.isnan(est) | np.isnan(band))
    e, b = est[m], band[m]
    c = np.corrcoef(e, b)[0, 1] if len(e) > 5 else np.nan
    s = f"{name:<40} 에폭 {len(e):4d} | 상관 {c:+.2f} | MAE {np.abs(e - b).mean():5.1f} | 편향 {np.mean(e - b):+5.1f}"
    if per_block:
        blk = ((t[m] - t[m][0]) // 300).astype(int)
        g = pd.DataFrame({"e": e, "b": b, "k": blk}).groupby("k").mean()
        c5 = np.corrcoef(g.e, g.b)[0, 1] if len(g) > 8 else np.nan
        s += f" || 5분 구간 {len(g):3d} 상관 {c5:+.2f} MAE {np.abs(g.e - g.b).mean():5.1f}"
    print(s)
    return c


def main():
    ph = read_phase()
    sess = ["M01_night2", "M01_night4"]
    N = {s: build_night(s, ph) for s in sess}
    for s in sess:
        E, _ = N[s]
        print(f"{s}: 유효 창 {E.ok.mean():.0%}, 밴드 심박 평균 {E.band.mean():.1f} (표준편차 {E.band.std():.1f})")

    if os.environ.get("SKIP_A") != "1":
      print("\n=== A. 호흡 배음 제거 + 스펙트럼 피크 / Viterbi 추적 ===")
      for s in sess:
          E, sp = N[s]
          ok = E.ok.values
          for ci, nm in ((0, "heart_phase"), (1, "total_phase")):
              S = np.stack([x[ci] if x is not None else np.full(len(GRID), 1 / len(GRID)) for x in sp])
              peak = np.where(ok, GRID[S.argmax(1)], np.nan)
              metrics(f"{s[-6:]} {nm} 피크", peak.astype(float), E.band.values, E.t.values)
              tr = viterbi_track(S, ok).astype(float); tr[~ok] = np.nan
              metrics(f"{s[-6:]} {nm} Viterbi 추적", tr, E.band.values, E.t.values)

    print("\n=== B. 스펙트럼 특징 -> 밴드 심박 회귀 (한 밤 학습 -> 다른 밤 평가) ===")
    def feats(s):
        E, sp = N[s]
        X = []
        for x, ok in zip(sp, E.ok):
            X.append(np.concatenate([x[0][::3] * 100, x[1][::3] * 100]) if x is not None else np.full(2 * len(GRID[::3]), np.nan))
        X = pd.DataFrame(X)
        X.columns = [f"s{i}" for i in range(X.shape[1])]
        X["motion"] = E.motion.values; X["hsd"] = E.hsd.values; X["rr_hz"] = E.rr_hz.values
        X["snr_h"] = E.snr_h.values; X["snr_t"] = E.snr_t.values
        for w in (10, 40):
            X[f"mot_m{w}"] = E.motion.rolling(w, min_periods=1, center=True).mean().values
        return X.fillna(X.median()).fillna(0), E
    for tr, te in ((sess[0], sess[1]), (sess[1], sess[0])):
        Xtr, Etr = feats(tr); Xte, Ete = feats(te)
        mtr = Etr.ok.values & Etr.band.notna().values
        for name, model in (("릿지", Ridge(alpha=50.0)), ("GBM(얕게)", HistGradientBoostingRegressor(max_iter=120, learning_rate=0.05, max_depth=3, min_samples_leaf=30, random_state=0))):
            pred = model.fit(Xtr[mtr], Etr.band.values[mtr]).predict(Xte)
            pred = np.where(Ete.ok.values, pred, np.nan)
            metrics(f"{tr[-6:]}->{te[-6:]} 스펙트럼 {name}", pred, Ete.band.values, Ete.t.values)

    print("\n=== C. 시간/수면 사전지식 + 센서 측정 결합 ===")
    # 사전지식: 밤 경과 시간만으로 밴드 심박 예측 (센서 측정 없음) — 얼마나 설명되는지 기준선
    for tr, te in ((sess[0], sess[1]), (sess[1], sess[0])):
        Etr, Ete = N[tr][0], N[te][0]
        pr = HistGradientBoostingRegressor(max_iter=80, learning_rate=0.05, max_depth=2, min_samples_leaf=40, random_state=0)
        m = Etr.band.notna().values
        pr.fit(Etr[["min_since", "frac"]][m], Etr.band[m])
        p0 = pr.predict(Ete[["min_since", "frac"]])
        metrics(f"{tr[-6:]}->{te[-6:]} 시간만(센서 없음)", p0, Ete.band.values, Ete.t.values)
        # 시간 + 센서 특징(조용함 지수 포함)
        Xtr, _ = feats(tr); Xte, _ = feats(te)
        Xtr = pd.concat([Xtr.reset_index(drop=True), Etr[["min_since", "frac"]].reset_index(drop=True)], axis=1)
        Xte = pd.concat([Xte.reset_index(drop=True), Ete[["min_since", "frac"]].reset_index(drop=True)], axis=1)
        Xtr.columns = Xtr.columns.astype(str); Xte.columns = Xte.columns.astype(str)
        mtr = Etr.band.notna().values
        pr2 = HistGradientBoostingRegressor(max_iter=120, learning_rate=0.05, max_depth=3, min_samples_leaf=30, random_state=0)
        p1 = pr2.fit(Xtr[mtr], Etr.band.values[mtr]).predict(Xte)
        metrics(f"{tr[-6:]}->{te[-6:]} 시간 + 센서 스펙트럼", p1, Ete.band.values, Ete.t.values)


if __name__ == "__main__":
    main()
