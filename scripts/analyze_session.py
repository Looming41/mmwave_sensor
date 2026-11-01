"""
collect_session.py로 기록한 세션을 분석한다: mmWave 값 vs PPG 기준 심박, mmWave 호흡 vs 페이스 호흡(메트로놈).
  - PPG 심박: 0.7~3.5Hz 대역통과 후 피크 간격의 중앙값 (30초 창, 15초 간격)
  - mmWave: 같은 창에서 0이 아닌 값의 중앙값 (센서가 사람을 못 잡은 구간 0은 제외하고, 제외 비율을 같이 표시)
  - 지표: MAE, 편향(bias), 일치한계(Bland-Altman, bias +-1.96SD), 5 BPM 이내 비율
주의: PPG는 교육용 저가 센서라 '참고 기준'이다. 결과 표기에 반드시 명시할 것.

사용법: python3 scripts/analyze_session.py data/own/<세션> [<세션> ...]
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

WIN, STEP = 30, 15


def ppg_hr(ppg, t0, t1):
    seg = ppg[(ppg.t_pc >= t0) & (ppg.t_pc < t1)]
    if len(seg) < 200:
        return np.nan
    fs = len(seg) / (seg.t_pc.iloc[-1] - seg.t_pc.iloc[0])
    x = seg.value.to_numpy(float)
    x = sosfiltfilt(butter(3, [0.7, 3.5], btype="band", fs=fs, output="sos"), x - x.mean())
    pk, _ = find_peaks(x, distance=int(0.33 * fs), prominence=np.std(x) * 0.5)
    if len(pk) < 8:
        return np.nan
    return 60.0 / np.median(np.diff(seg.t_pc.to_numpy()[pk]))


def summarize(name, est, ref):
    ok = ~(np.isnan(est) | np.isnan(ref))
    est, ref = est[ok], ref[ok]
    if len(est) < 2:
        print(f"  {name}: 비교 가능한 창이 부족 ({len(est)}개)")
        return
    d = est - ref
    print(f"  {name}: 창 {len(d)}개 | MAE {np.mean(np.abs(d)):.2f} | 편향 {d.mean():+.2f} | "
          f"일치한계 {d.mean() - 1.96 * d.std():+.1f}~{d.mean() + 1.96 * d.std():+.1f} | "
          f"{'5' if 'HR' in name else '2'} 이내 {np.mean(np.abs(d) <= (5 if 'HR' in name else 2)):.3f}")


def analyze(path):
    meta = json.load(open(os.path.join(path, "meta.json")))
    mm = pd.read_csv(os.path.join(path, "mmwave.csv"))
    mm = mm[~mm.updated_at.astype(str).str.startswith("ERR")].copy()
    for c in ("heart_rate", "breath_rate"):
        mm[c] = pd.to_numeric(mm[c], errors="coerce")
    print(f"\n[{meta['session']}] 피험자 {meta['subject']} / {meta['posture']} / 페이스 {meta.get('pace_bpm')} / {meta.get('distance_note')}")
    print(f"  mmWave 샘플 {len(mm)}개, HR=0 비율 {np.mean(mm.heart_rate == 0):.2f}, RR=0 비율 {np.mean(mm.breath_rate == 0):.2f}")

    if meta.get("manual_hr"):
        man = np.array([float(v) for v in str(meta["manual_hr"]).split(",")])
        h = mm.heart_rate[mm.heart_rate > 0]
        print(f"  맥박 직접 센 값 {man.tolist()} (평균 {man.mean():.1f}) vs mmWave 심박 중앙값 {h.median():.1f} "
              f"(0 제외 {len(h)}/{len(mm)}개) -> 차이 {h.median() - man.mean():+.1f} BPM  [참고용: 평균 수준만 비교]")

    ppg_path = os.path.join(path, "ppg.csv")
    ppg = pd.read_csv(ppg_path) if os.path.exists(ppg_path) else None
    t_start, t_end = mm.t_pc.min(), mm.t_pc.max()
    hr_e, hr_r, rr_e = [], [], []
    for t0 in np.arange(t_start, t_end - WIN, STEP):
        w = mm[(mm.t_pc >= t0) & (mm.t_pc < t0 + WIN)]
        h = w.heart_rate[w.heart_rate > 0]
        b = w.breath_rate[w.breath_rate > 0]
        hr_e.append(h.median() if len(h) >= 5 else np.nan)
        rr_e.append(b.median() if len(b) >= 5 else np.nan)
        if ppg is not None:
            hr_r.append(ppg_hr(ppg, t0, t0 + WIN))
        elif "band_hr" in mm.columns:
            bh = pd.to_numeric(w.band_hr, errors="coerce")
            bh = bh[bh > 0]
            hr_r.append(bh.median() if len(bh) >= 5 else np.nan)
        else:
            hr_r.append(np.nan)
    hr_e, hr_r, rr_e = map(np.array, (hr_e, hr_r, rr_e))
    summarize("HR (mmWave vs PPG/밴드)", hr_e, hr_r)
    if meta.get("pace_bpm"):
        summarize("RR (mmWave vs 페이스)", rr_e, np.full(len(rr_e), float(meta["pace_bpm"])))
    return pd.DataFrame({"session": meta["session"], "hr_mm": hr_e, "hr_ppg": hr_r, "rr_mm": rr_e,
                         "pace": meta.get("pace_bpm")})


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    allf = pd.concat([analyze(p) for p in sys.argv[1:]])
    if len(sys.argv) > 2:
        print("\n[전체 합산]")
        summarize("HR (mmWave vs PPG/밴드)", allf.hr_mm.to_numpy(float), allf.hr_ppg.to_numpy(float))
        p = allf.dropna(subset=["pace"])
        if len(p):
            summarize("RR (mmWave vs 페이스)", p.rr_mm.to_numpy(float), p.pace.to_numpy(float))
