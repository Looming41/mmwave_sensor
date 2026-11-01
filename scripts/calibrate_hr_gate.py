"""
mmWave 심박에서 '쓸 수 있는 구간'을 찾고(품질 게이트) 그 구간만 보정한다.
  1) 에폭(30초)별 품질 지표: 유효 비율, 거리 변동(움직임 거친 지표), 에폭 안 심박 흔들림, 직전 에폭과 같은 값(고착)
  2) 게이트 후보별로 밴드 곡선과의 5분 구간 일치도(편향, MAE, 상관)와 사용 가능 비율(커버리지)
  3) 게이트를 통과한 구간에서 선형 보정(밴드 ~ a*mmWave + b)을 1시간 구간 교차검증으로 평가
주의: 한 사람 한 밤. 게이트 후보는 사전에 정한 소수만 비교(데이터 파헤치기 방지). 결과는 '이 밤의 방향성' 확인용.

사용법: python3 scripts/calibrate_hr_gate.py [--session M01_night1]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(__file__))
from analyze_night_vs_band import EPOCH, epochs, load  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def build(session):
    mm, st, hr = load(session)
    ep = epochs(mm, st, hr)
    t = mm.t_pc.values
    d = mm.distance_cm.values
    h = mm.heart_rate.values
    edges = ep.t.values - EPOCH / 2
    i0, i1 = np.searchsorted(t, edges), np.searchsorted(t, edges + EPOCH)
    rows = []
    for a, b in zip(i0, i1):
        dd = d[a:b][~np.isnan(d[a:b])]
        hh = h[a:b]
        hv = hh[hh > 0]
        rows.append({"n_jump": int((np.abs(np.diff(dd)) > 2).sum()) if len(dd) > 2 else 0,
                     "d_std": dd.std() if len(dd) > 2 else np.nan,
                     "hr_sd": hv.std() if len(hv) >= 3 else np.nan,
                     "hr_nuniq": len(np.unique(hv)) if len(hv) else 0})
    ep = pd.concat([ep, pd.DataFrame(rows)], axis=1)
    ep["stuck"] = ep.hr.diff().eq(0)
    # 밴드 곡선은 약 1.5분 해상도: 같은 5분 구간끼리 비교
    ep["blk"] = ((ep.t - ep.t.iloc[0]) // 300).astype(int)
    return ep


GATES = {
    "게이트 없음(유효값만)": lambda e: e.hr.notna(),
    "유효 비율 ≥ 0.8": lambda e: e.hr.notna() & (e.hr_valid >= 0.8),
    "거리 안정(n_jump ≤ 3)": lambda e: e.hr.notna() & (e.n_jump <= 3),
    "고착 제외(직전과 다른 값)": lambda e: e.hr.notna() & ~e.stuck,
    "에폭 안 변동 있음(hr_sd ≥ 1)": lambda e: e.hr.notna() & (e.hr_sd >= 1),
    "유효 ≥ 0.8 & 고착 제외": lambda e: e.hr.notna() & (e.hr_valid >= 0.8) & ~e.stuck,
    "거리 안정 & 고착 제외": lambda e: e.hr.notna() & (e.n_jump <= 3) & ~e.stuck,
}


def agg(ep, mask):
    g = ep[mask].groupby("blk").agg(hr=("hr", "median"), band=("band_hr", "mean"), n=("hr", "size"))
    g = g[g.n >= 2].dropna()
    return g


def stats(g):
    if len(g) < 8:
        return None
    d = g.hr - g.band
    return {"blocks": len(g), "bias": d.mean(), "mae": d.abs().mean(), "corr": g.hr.corr(g.band)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="M01_night1")
    a = ap.parse_args()
    ep = build(a.session)
    total_blk = ep.blk.nunique()
    print(f"에폭 {len(ep)}개, 5분 구간 {total_blk}개\n")
    print(f"{'게이트':<26}{'커버리지':>9}{'구간수':>7}{'편향':>8}{'MAE':>7}{'상관':>7}")
    res = {}
    for name, fn in GATES.items():
        g = agg(ep, fn(ep))
        s = stats(g)
        cov = fn(ep).mean()
        if s:
            print(f"{name:<26}{cov:>8.0%}{s['blocks']:>7}{s['bias']:>+8.1f}{s['mae']:>7.1f}{s['corr']:>7.2f}")
            res[name] = {**s, "coverage": float(cov)}
        else:
            print(f"{name:<26}{cov:>8.0%}   (구간 부족)")

    # 밴드가 변하는 구간에서만 상관이 의미 있으므로, 밴드 변동 정도도 같이 확인
    g = agg(ep, GATES["게이트 없음(유효값만)"](ep))
    print(f"\n참고: 밴드 5분 구간 심박 표준편차 {g.band.std():.1f} BPM, mmWave {g.hr.std():.1f} BPM "
          f"(밴드가 거의 안 변하면 상관이 낮게 나오는 것이 자연스러움)")

    # 시간대별 일치(게이트 없음): 시간이 지나며 맞는 구간이 있는지
    g2 = g.copy()
    g2["hour"] = (g2.index * 5 // 60).astype(int)
    print("\n시간대별(경과 시간) 편향/MAE/구간수:")
    for h, x in g2.groupby("hour"):
        d = x.hr - x.band
        print(f"  {h}시간째: 구간 {len(x):2d} | 편향 {d.mean():+5.1f} | MAE {d.abs().mean():4.1f} | mmWave {x.hr.mean():.0f} vs 밴드 {x.band.mean():.0f}")

    # 각 게이트에 선형 보정 + 1시간 구간 교차검증
    print("\n게이트별 선형 보정 효과 (1시간 구간 교차검증, 보정 전→후 MAE / 상관):")
    best = None
    for name, fn in GATES.items():
        g = agg(ep, fn(ep))
        if len(g) < 20:
            continue
        g["hour"] = (g.index * 5 // 60).astype(int)
        pred = np.full(len(g), np.nan)
        for h in g.hour.unique():
            te = (g.hour == h).values
            tr = (g.hour - h).abs().values > 0
            if tr.sum() < 10:
                continue
            pred[te] = LinearRegression().fit(g.hr.values[tr, None], g.band.values[tr]).predict(g.hr.values[te, None])
        ok = ~np.isnan(pred)
        mae0 = np.abs(g.hr.values[ok] - g.band.values[ok]).mean()
        mae1 = np.abs(pred[ok] - g.band.values[ok]).mean()
        c1 = np.corrcoef(pred[ok], g.band.values[ok])[0, 1]
        # 평균값만 찍는 기준선(밴드 평균 상수): 보정이 변화를 따라갔는지 가려내는 용도
        const = np.abs(g.band.values[ok] - g.band.values[ok].mean()).mean()
        lr = LinearRegression().fit(g.hr.values[:, None], g.band.values)
        print(f"  {name:<26} {mae0:5.1f} → {mae1:5.1f} (상수 기준선 {const:4.1f}) | 상관 {g.hr.corr(g.band):+.2f} | 기울기 {lr.coef_[0]:+.2f}")
        res[name]["cv_mae_after"] = float(mae1)
        res[name]["const_baseline_mae"] = float(const)
        res[name]["slope"] = float(lr.coef_[0])
    json.dump(res, open(os.path.join(ROOT, "monitor", f"{a.session}_hr_gate.json"), "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
