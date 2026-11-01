"""
센서 원본 위상(phase_log.csv: total/breath/heart, 약 10Hz)에서 직접 심박·호흡·움직임을 뽑아 밴드와 비교한다.
  - 심박: heart_phase 30초 창 FFT 피크(0.8~2.0Hz) / 호흡: breath_phase 피크(0.1~0.5Hz)
  - 움직임: total_phase 변화량(30초 창의 |diff| 평균) -> 수면 단계별 분포 확인
  - 센서 내장 심박(mmwave.csv)과 같은 5분 구간 기준으로 밴드 곡선과의 상관 비교
한계: 센서가 위상을 소수점 두 자리로 출력, 사람이 없을 때(재실 0) 값이 0. 한 밤.
사용법: python3 scripts/analyze_phase_vs_band.py --session M01_night2
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from analyze_night_vs_band import EPOCH, epochs, load  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def peak_bpm(x, fs, lo, hi, nfft=2048):
    x = x - x.mean()
    if np.abs(x).max() < 1e-6:
        return np.nan, 0.0
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / fs)
    m = (f >= lo) & (f <= hi)
    i = np.argmax(p[m])
    return f[m][i] * 60, p[m][i] / (p[m].sum() + 1e-12)  # 피크 선명도


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="M01_night2")
    a = ap.parse_args()
    mm, st, hr = load(a.session)
    ep = epochs(mm, st, hr)
    ph = pd.read_csv(os.path.join(ROOT, "data", "processed", "phase_log.csv"), on_bad_lines="skip")
    for c in ph.columns:
        ph[c] = pd.to_numeric(ph[c], errors="coerce")
    ph = ph.dropna()
    t = ph.t_pc.values
    rows = []
    for c0 in ep.t.values - EPOCH / 2:
        i, j = np.searchsorted(t, c0), np.searchsorted(t, c0 + EPOCH)
        w = ph.iloc[i:j]
        if len(w) < EPOCH * 8:
            rows.append({"hr_raw": np.nan, "hr_q": 0, "rr_raw": np.nan, "rr_q": 0, "motion": np.nan, "amp_h": np.nan})
            continue
        hb, hq = peak_bpm(w.heart_phase.values, 10, 0.8, 2.0)
        rb, rq = peak_bpm(w.breath_phase.values, 10, 0.1, 0.5)
        rows.append({"hr_raw": hb, "hr_q": hq, "rr_raw": rb, "rr_q": rq,
                     "motion": np.abs(np.diff(w.total_phase.values)).mean(), "amp_h": w.heart_phase.std()})
    r = pd.concat([ep, pd.DataFrame(rows)], axis=1)
    print(f"위상 에폭 커버리지 {r.motion.notna().mean():.0%} / 센서 내장 심박 유효 {r.hr.notna().mean():.0%}")
    r["blk"] = ((r.t - r.t.iloc[0]) // 300).astype(int)

    print("\n[심박] 5분 구간 비교 (밴드 대비)")
    for name, col, q in (("센서 내장", "hr", None), ("원본 위상 FFT", "hr_raw", None), ("원본 위상 FFT(선명도 상위 50%)", "hr_raw", "hr_q")):
        d = r.copy()
        if q:
            d = d[d[q] >= d[q].median()]
        g = d.groupby("blk").agg(x=(col, "median"), b=("band_hr", "mean"), n=(col, "count")).dropna()
        g = g[g.n >= 3]
        if len(g) > 8:
            print(f"  {name:<28} 구간 {len(g):3d} | 편향 {(g.x - g.b).mean():+5.1f} | MAE {(g.x - g.b).abs().mean():5.1f} | 상관 {g.x.corr(g.b):+.2f}")

    print("\n[호흡] 원본 위상 vs 센서 내장 (두 값끼리 일치도, 정답 아님)")
    both = r.dropna(subset=["rr", "rr_raw"])
    print(f"  에폭 {len(both)}개 | 상관 {both.rr.corr(both.rr_raw):+.2f} | 원본 위상 호흡 평균 {r.rr_raw.mean():.1f}, 센서 내장 {r.rr.mean():.1f}")

    print("\n[수면 단계별 위상 지표] (움직임=total_phase 변화량, 호흡=원본 위상, 심박진폭)")
    print(r.groupby("stage").agg(n=("motion", "size"), motion=("motion", "mean"), rr_raw=("rr_raw", "mean"),
                                rr_q=("rr_q", "mean"), amp_heart=("amp_h", "mean")).round(3).to_string())
    from scipy.stats import kruskal
    gs = [x.motion.dropna().values for _, x in r.groupby("stage")]
    print(f"  움직임 단계 간 차이 검정(Kruskal-Wallis) p = {kruskal(*gs).pvalue:.3g}")
    r.to_csv(os.path.join(ROOT, "data", "own", a.session, "ref", "phase_epoch_features.csv"), index=False)


if __name__ == "__main__":
    main()
