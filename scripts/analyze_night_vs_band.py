"""
밤샘 mmWave 기록 vs 샤오미 밴드(앱 그래프를 디지털화한 값) 비교 분석 + 센서 보정.
  A. 심박: 시간 정렬(시차 추정) -> 편향/MAE/상관 -> 보정(선형, 시간 구간 교차검증) 효과
  B. 호흡: 밴드에 호흡 기준이 없어서 '수면 단계별 생리 패턴'(깊은 수면에서 호흡이 느리고 규칙적, REM은 불규칙)으로 타당성 확인
  C. 수면단계: 센서 심박·호흡 -> 기존 모델(잡음 증강 / 깨끗한 학습) 그대로 적용 -> 밴드 단계와 일치도(κ),
     같은 밤 안에서 시간 구간 교차검증으로 센서 맞춤 소형 모델도 시험
주의: 한 사람 한 밤. 밴드는 정답이 아니라 상용 제품 기준. 시간 구간 교차검증은 같은 밤 안의 자기상관 때문에 낙관적일 수 있다.

사용법: python3 scripts/analyze_night_vs_band.py [--session M01_night1]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score

sys.path.insert(0, os.path.dirname(__file__))
from evaluate_kappa_4class import BiGRUClassifier, MODELS, device  # noqa: E402
from sensor_noise_robustness import make_feats  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
EPOCH = 30


def load(session):
    d = os.path.join(ROOT, "data", "own", session)
    mm = pd.read_csv(os.path.join(d, "mmwave.csv"))
    mm = mm[~mm.updated_at.astype(str).str.startswith("ERR")].copy()
    for c in ("heart_rate", "breath_rate", "distance_cm", "presence"):
        mm[c] = pd.to_numeric(mm[c], errors="coerce")
    st = pd.read_csv(os.path.join(d, "ref", "band_stage_digitized.csv"))
    hr = pd.read_csv(os.path.join(d, "ref", "band_hr_digitized.csv"))
    return mm, st, hr


def epochs(mm, st, hr):
    t0 = max(st.t.iloc[0], mm.t_pc.iloc[0])
    t1 = min(st.t.iloc[-1], mm.t_pc.iloc[-1])
    edges = np.arange(t0, t1, EPOCH)
    rows = []
    valid = (mm.heart_rate > 0) & (mm.presence == 1)
    vb = (mm.breath_rate > 0) & (mm.presence == 1)
    idx = np.searchsorted(mm.t_pc.values, edges)
    idx_end = np.searchsorted(mm.t_pc.values, edges + EPOCH)
    for e, i, j in zip(edges, idx, idx_end):
        w = mm.iloc[i:j]
        h = w.heart_rate[valid.iloc[i:j]]
        b = w.breath_rate[vb.iloc[i:j]]
        rows.append({"t": e + EPOCH / 2, "n": len(w), "hr": h.median() if len(h) >= 3 else np.nan,
                     "rr": b.median() if len(b) >= 3 else np.nan, "hr_valid": len(h) / max(len(w), 1),
                     "dist": w.distance_cm.median()})
    ep = pd.DataFrame(rows)
    k = np.searchsorted(st.t.values, ep.t.values).clip(0, len(st) - 1)
    ep["stage"] = st.stage.values[k]
    ep["band_hr"] = np.interp(ep.t, hr.t, hr.hr, left=np.nan, right=np.nan)
    ep["min_since"] = (ep.t - ep.t.iloc[0]) / 60
    return ep


def best_lag(ep, max_min=20):
    """mmWave 심박(5분 이동 중앙값)과 밴드 심박의 상관이 최대인 시차(분). +면 밴드가 늦음."""
    a = ep.hr.rolling(10, min_periods=4, center=True).median()
    best = (0, -9)
    for lag in range(-max_min, max_min + 1):
        sh = int(lag * 60 / EPOCH)
        b = ep.band_hr.shift(-sh)
        m = a.notna() & b.notna()
        if m.sum() > 100:
            c = a[m].corr(b[m])
            if c > best[1]:
                best = (lag, c)
    return best


def metr(est, ref):
    m = ~(np.isnan(est) | np.isnan(ref))
    e, r = est[m], ref[m]
    d = e - r
    return {"n": int(m.sum()), "bias": float(d.mean()), "mae": float(np.abs(d).mean()),
            "corr": float(np.corrcoef(e, r)[0, 1]), "sd": float(d.std())}


def part_a(ep, out):
    print("\n=== A. 심박 (mmWave vs 밴드 곡선) ===")
    lag, c = best_lag(ep)
    print(f"시차 추정: {lag:+d}분 (상관 {c:.3f}) — 0에 가까우면 두 장치의 시계가 맞는 것")
    e5 = ep.copy()
    e5["blk"] = ((e5.t - e5.t.iloc[0]) // 300).astype(int)
    g = e5.groupby("blk").agg(hr=("hr", "median"), band=("band_hr", "mean"), valid=("hr_valid", "mean")).dropna()
    raw = metr(g.hr.values, g.band.values)
    print(f"5분 구간 {raw['n']}개: 편향 {raw['bias']:+.1f} BPM, MAE {raw['mae']:.1f}, 상관 {raw['corr']:.2f}, 차이 표준편차 {raw['sd']:.1f}")
    # 선형 보정 + 1시간 구간 교차검증
    g["hour"] = (g.index * 5 // 60).astype(int)
    pred_lin, pred_bias = np.full(len(g), np.nan), np.full(len(g), np.nan)
    for h in g.hour.unique():
        te = (g.hour == h).values
        tr = ~te & ((g.hour - h).abs() > 0).values
        if tr.sum() < 10:
            continue
        pred_lin[te] = LinearRegression().fit(g.hr.values[tr, None], g.band.values[tr]).predict(g.hr.values[te, None])
        pred_bias[te] = g.hr.values[te] - (g.hr.values[tr] - g.band.values[tr]).mean()
    for name, p in (("보정 전", g.hr.values), ("편향만 보정(교차검증)", pred_bias), ("선형 보정(교차검증)", pred_lin)):
        m = metr(p, g.band.values)
        print(f"  {name:<22} MAE {m['mae']:.1f} | 편향 {m['bias']:+.1f} | 상관 {m['corr']:.2f}")
    lr = LinearRegression().fit(g.hr.values[:, None], g.band.values)
    print(f"전체 적합 보정식: 보정심박 = {lr.coef_[0]:.3f} x mmWave + {lr.intercept_:.1f}")
    out["hr"] = {"lag_min": lag, "raw": raw, "cv_bias_mae": metr(pred_bias, g.band.values)["mae"],
                 "cv_linear_mae": metr(pred_lin, g.band.values)["mae"], "slope": float(lr.coef_[0]), "intercept": float(lr.intercept_)}
    return float(lr.coef_[0]), float(lr.intercept_), lag


def part_b(ep, out):
    print("\n=== B. 호흡: 수면 단계별 생리 패턴 (밴드에 호흡 정답이 없어 간접 확인) ===")
    ep = ep.copy()
    ep["blk"] = ((ep.t - ep.t.iloc[0]) // 300).astype(int)
    rows = []
    for _, g in ep.groupby("blk"):
        st = g.stage.mode().iloc[0]
        if g.rr.notna().sum() >= 4:
            rows.append((st, g.rr.mean(), g.rr.std(), g.hr.mean(), g.hr_valid.mean()))
    d = pd.DataFrame(rows, columns=["stage", "rr_mean", "rr_sd", "hr_mean", "valid"])
    print(d.groupby("stage").agg(n=("rr_mean", "size"), rr_mean=("rr_mean", "mean"), rr_sd=("rr_sd", "mean"),
                                 hr_mean=("hr_mean", "mean"), valid=("valid", "mean")).round(2).to_string())
    print("기대 패턴: 깊은 수면 호흡 느리고 규칙적(rr_sd 작음), REM은 불규칙(rr_sd 큼). 뚜렷하지 않으면 센서 호흡의 신뢰도가 낮다는 뜻.")
    out["breath_by_stage"] = d.groupby("stage").mean().round(3).to_dict()
    print(f"전체 호흡 평균 {ep.rr.mean():.1f} (표준편차 {ep.rr.std():.1f}), 값 누락 에폭 {ep.rr.isna().mean() * 100:.0f}%")


def logits(model_path, X, n_classes):
    ck = torch.load(model_path, map_location=device, weights_only=False)
    m = BiGRUClassifier(len(ck["features"]), n_classes).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    with torch.no_grad():
        return torch.softmax(m(torch.from_numpy(X).to(device)), 1).cpu().numpy()


def stage_windows(ep, hr_series, ns):
    h = pd.Series(hr_series).ffill().bfill().to_numpy()
    r = ep.rr.ffill().bfill().to_numpy()
    F = (make_feats(h, r, ep.min_since.values) - ns["mean"]) / ns["std"]
    W = 20
    X = np.stack([F[i - W + 1:i + 1] for i in range(W - 1, len(F))]).astype(np.float32)
    return X


def kappa_ci(y, p, rng, blk=20, n=300):
    ks = []
    nb = len(y) // blk
    for _ in range(n):
        idx = np.concatenate([np.arange(b * blk, (b + 1) * blk) for b in rng.integers(0, nb, nb)])
        ks.append(cohen_kappa_score(y[idx], p[idx]))
    return np.percentile(ks, [2.5, 97.5])


def part_c(ep, out, cal):
    print("\n=== C. 수면단계 (센서 -> 모델 -> 밴드 단계와 비교, 4/3단계) ===")
    ns = np.load(os.path.join(ROOT, "data", "processed", "sleep_windows_cache", "norm_stats.npz"), allow_pickle=True)
    ns = {"mean": ns["mean"], "std": ns["std"]}
    y = ep.stage.values[19:]
    labs = np.array(["Wake", "Light", "Deep", "REM"])
    print("밴드 단계 분포(에폭):", pd.Series(y).value_counts().to_dict())
    rng = np.random.default_rng(0)
    a, b, _ = cal
    hr_raw = ep.hr.values
    variants = {"센서 값 그대로": hr_raw, "심박 선형 보정 적용(적합 전체, 낙관적)": a * hr_raw + b}
    res = {}
    for mname, path in (("잡음 증강 모델", "sleep_bigru_5stage_noiseaug.pt"), ("깨끗한 학습 모델", "sleep_bigru_5stage_w0.5.pt")):
        for vname, hv in variants.items():
            X = stage_windows(ep, hv, ns)
            p5 = logits(os.path.join(MODELS, path), X, 5)
            p4 = np.stack([p5[:, 0], p5[:, 1] + p5[:, 2], p5[:, 3], p5[:, 4]], 1)
            pred4 = labs[p4.argmax(1)]
            sl = y != "Wake"
            pred3 = labs[1 + p4[:, 1:].argmax(1)]
            k4 = cohen_kappa_score(y, pred4)
            k3 = cohen_kappa_score(y[sl], pred3[sl])
            lo, hi = kappa_ci(y[sl], pred3[sl], rng)
            print(f"  {mname} / {vname}: 4단계 정확도 {accuracy_score(y, pred4):.3f} κ {k4:.3f} | 수면 3단계(Light/Deep/REM) "
                  f"정확도 {accuracy_score(y[sl], pred3[sl]):.3f} κ {k3:.3f} (95% 구간 {lo:.2f}~{hi:.2f}) | 예측분포 {pd.Series(pred3[sl]).value_counts().to_dict()}")
            res[f"{mname}|{vname}"] = {"acc4": accuracy_score(y, pred4), "k4": k4, "acc3": accuracy_score(y[sl], pred3[sl]), "k3": k3}
    base = pd.Series(y[y != "Wake"]).value_counts(normalize=True).max()
    print(f"  참고: 항상 가장 흔한 단계만 찍으면 3단계 정확도 {base:.3f}, κ 0")
    out["stage_zero_shot"] = res

    # 같은 밤 안에서 센서 맞춤 소형 모델(시간 구간 교차검증, 구간 사이 10분 간격)
    feats = pd.DataFrame({"hr": pd.Series(hr_raw).ffill().bfill(), "rr": ep.rr.ffill().bfill()})
    for c in ("hr", "rr"):
        s = feats[c]
        feats[f"{c}_m5"] = s.rolling(10, min_periods=1).mean()
        feats[f"{c}_sd5"] = s.rolling(10, min_periods=2).std().fillna(0)
        feats[f"{c}_m20"] = s.rolling(40, min_periods=1).mean()
        feats[f"{c}_sd20"] = s.rolling(40, min_periods=2).std().fillna(0)
    feats["min_since"] = ep.min_since.values
    feats["hr_valid"] = ep.hr_valid.values
    yy = ep.stage.values
    sl = yy != "Wake"
    blk = ((ep.t - ep.t.iloc[0]) // 3600).astype(int).values
    pred = np.full(len(yy), "", dtype=object)
    for h in np.unique(blk):
        te = blk == h
        gap = np.zeros(len(yy), bool)
        idx = np.where(te)[0]
        gap[max(0, idx.min() - 20):idx.max() + 21] = True
        tr = ~gap & sl
        if tr.sum() < 200 or len(np.unique(yy[tr])) < 2:
            continue
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=0).fit(feats[tr], yy[tr])
        pred[te] = clf.predict(feats[te])
    m = (pred != "") & sl
    k = cohen_kappa_score(yy[m], pred[m])
    print(f"  센서 맞춤 소형 모델(같은 밤, 1시간 구간 교차검증): 수면 3단계 정확도 {accuracy_score(yy[m], pred[m]):.3f} κ {k:.3f} (낙관적일 수 있음)")
    out["stage_personal_cv"] = {"acc3": accuracy_score(yy[m], pred[m]), "k3": k}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="M01_night1")
    a = ap.parse_args()
    mm, st, hr = load(a.session)
    ep = epochs(mm, st, hr)
    print(f"비교 구간: {pd.to_datetime(ep.t.iloc[0], unit='s', utc=True).tz_convert('Asia/Seoul'):%H:%M} ~ "
          f"{pd.to_datetime(ep.t.iloc[-1], unit='s', utc=True).tz_convert('Asia/Seoul'):%H:%M} | 에폭(30초) {len(ep)}개 | "
          f"심박 유효 {ep.hr.notna().mean() * 100:.0f}% / 호흡 유효 {ep.rr.notna().mean() * 100:.0f}%")
    out = {}
    cal = part_a(ep, out)
    part_b(ep, out)
    part_c(ep, out, cal)
    json.dump(out, open(os.path.join(ROOT, "monitor", f"{a.session}_vs_band.json"), "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
