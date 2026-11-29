"""
밴드 보정 수면단계 모델을 한 밤의 mmWave 기록에 적용한다 (후향/오프라인, 아침 리포트용).
  - 입력: data/own/<세션>/mmwave.csv (+ 취침/기상 시각 -> --start/--end 로 구간 지정)
  - 출력: 30초 단위 단계(Light/Deep/REM) CSV, 단계별 시간 요약, (밴드 데이터가 있으면) 밴드와의 일치도
주의: 한 사람 세 밤으로 맞춘 모델. 3밤 한 밤씩 빼기 검증에서 κ ≈ 0.1(약함, 밤마다 편차 큼). 취침 시각이 필요하다(밤 경과 시간 특징).

사용법: python3 scripts/predict_stage_from_sensor.py --session M01_night3 --start "2026-10-26 03:40" --end "2026-10-26 11:20"
        (밴드 캡처를 이미 digitize_band_charts.py로 변환했다면 --start/--end 생략 가능: ref/band_stage_digitized.csv 구간 사용)
"""
import argparse
import datetime as dt
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score

sys.path.insert(0, os.path.dirname(__file__))
import fit_stage_to_band as f  # noqa: E402
from analyze_night_vs_band import EPOCH  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
TZ = dt.timezone(dt.timedelta(hours=9))


def table_from_mm(session, start, end):
    mm = pd.read_csv(os.path.join(ROOT, "data", "own", session, "mmwave.csv"))
    mm = mm[~mm.updated_at.astype(str).str.startswith("ERR")].copy()
    for c in ("heart_rate", "breath_rate", "distance_cm", "presence"):
        mm[c] = pd.to_numeric(mm[c], errors="coerce")
    ref = os.path.join(ROOT, "data", "own", session, "ref", "band_stage_digitized.csv")
    if start:
        t0 = dt.datetime.fromisoformat(start).replace(tzinfo=TZ).timestamp()
        t1 = dt.datetime.fromisoformat(end).replace(tzinfo=TZ).timestamp()
        st = pd.DataFrame({"t": [t0, t1], "stage": ["Light", "Light"]})
    else:
        st = pd.read_csv(ref)
    # f.epoch_table은 load()를 쓰므로, 같은 계산을 mm/st로 직접 수행하도록 임시 대체
    orig = f.load
    f.load = lambda s: (mm, st, None)
    try:
        ep = f.epoch_table(session)
    finally:
        f.load = orig
    return ep, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--mode", choices=["three", "fit", "deep", "gbm"], default="three",
                    help="three: Light/Deep/REM 3단계 v1(기본, 원본 위상 로그 필요, 3밤 한 밤씩 빼기 κ≈0.23), "
                         "deep: 깊은 수면 검출기 v3(REM은 Light로), gbm: 이전 76특징 모델(κ≈0.1)")
    ap.add_argument("--no-wifi", dest="wifi", action="store_false", help="레이더가 놓친 구간의 WiFi 대체(융합A) 끄기")
    ap.add_argument("--smooth", action="store_true", help="Viterbi 평활 적용(3밤 검증에서는 오히려 κ가 낮아져 기본은 끔)")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "sensor_stage_band_matched.joblib"))
    a = ap.parse_args()
    ep, st = table_from_mm(a.session, a.start, a.end)
    if a.mode == "fit":
        # 밴드 적합 부스팅(fit_stage_gbm_fit.py): B + P + W 전부. 결과는 stage_pred_fit.csv (기본 three 결과와 따로 저장)
        import eval_radar_wifi_fusion as FU
        import fit_three_stage as T
        import rem_phase_features as R
        import stage_opt_lib as L
        import wifi_stage_features as W
        b = joblib.load(os.path.join(ROOT, "models", "sensor_stage_fit_gbm_v1.joblib"))
        B = L.big_features(ep).add_prefix("B_").reset_index(drop=True)
        Pb = T.phase_block(R.feats_at(ep.t.values, R.load_phase())).reset_index(drop=True)
        WF = W.cached(a.session)
        Wb = FU.wifi_block(WF).reset_index(drop=True) if len(WF) == len(ep) else pd.DataFrame(0.5, index=range(len(ep)), columns=b["w_cols"])
        X = pd.concat([B, Pb, Wb], axis=1).reindex(columns=b["cols"]).fillna(0.5)
        pdp = b["deep"].predict_proba(X)[:, 1]
        prem = pd.Series(b["rem"].predict_proba(X)[:, 1]).rolling(b["rem_smooth"], min_periods=1, center=True).mean().values
        pred = FU.assign(FU.rank(pdp), FU.rank(prem))
        out = pd.DataFrame({"t": ep.t, "stage_pred": f.INV[pred], "p_deep": pdp.round(3), "p_rem": prem.round(3)})
        path = os.path.join(ROOT, "data", "own", a.session, "stage_pred_fit.csv")
        out.to_csv(path, index=False)
        if not a.start:
            y = ep.stage.map(f.LAB)
            ok = y.notna().values
            yy = y[ok].astype(int).values
            print(f"[적합 부스팅] 밴드와 비교: 정확도 {accuracy_score(yy, pred[ok]):.3f} | κ {cohen_kappa_score(yy, pred[ok]):+.3f} | "
                  f"Deep 대 나머지 κ {cohen_kappa_score(yy == 1, pred[ok] == 1):+.3f} | REM 대 나머지 κ {cohen_kappa_score(yy == 2, pred[ok] == 2):+.3f}")
        print(f"저장: {path}")
        return
    if a.mode == "three":
        import fit_three_stage as T
        import rem_phase_features as R
        b = joblib.load(os.path.join(ROOT, "models", "sensor_three_stage_v1.joblib"))
        F = R.feats_at(ep.t.values, R.load_phase())
        print(f"원본 위상 유효 비율 {F.ph_valid.mean():.0%}" + (" (낮음: 위상 로그가 없는 밤이면 --mode deep 사용)" if F.ph_valid.mean() < 0.3 else ""))
        pred, pdp, prem = T.predict_three(b, ep, F)
        wpath = os.path.join(ROOT, "models", "wifi_stage_v1.joblib")
        gone = ep.pres.values < 0.5
        if a.wifi and os.path.exists(wpath) and gone.any():
            # 융합A: 레이더가 사람을 놓친 에폭은 WiFi 점수로 대체(6·7·8일차 κ 0.166 -> 0.203, eval_radar_wifi_fusion.py)
            import eval_radar_wifi_fusion as FU
            import wifi_stage_features as W
            WF = W.cached(a.session)
            if len(WF) == len(ep) and WF.w_valid.mean() > 0.5:
                wb = joblib.load(wpath)
                Xw = FU.wifi_block(WF)[wb["cols"]]
                wd = wb["deep"].predict_proba(Xw)[:, 1]
                wr = pd.Series(wb["rem"].predict_proba(Xw)[:, 1]).rolling(wb["rem_smooth"], min_periods=1, center=True).mean().values
                sd = np.where(gone, FU.rank(wd), FU.rank(pdp))
                sr = np.where(gone, FU.rank(wr), FU.rank(prem))
                pred = FU.assign(sd, sr)
                print(f"WiFi 융합: 레이더가 놓친 에폭 {gone.mean():.0%}를 WiFi 점수로 대체")
            else:
                print("WiFi 특징 없음/길이 불일치: 레이더만 사용")
        import live_stage as LS
        out = pd.DataFrame({"t": ep.t, "stage_pred": f.INV[pred], "p_deep": pdp.round(3), "p_rem": prem.round(3), "radar_lost": gone,
                            "hr_est": LS.hr_estimate(ep.min_since.values, pdp, prem).round(1)})  # 시간+단계 기반 수면 심박 추정
        bpath = os.path.join(ROOT, "data", "own", a.session, "ref", "band_hr_digitized.csv")
        if os.path.exists(bpath):
            bh = pd.read_csv(bpath)
            g = pd.DataFrame({"e": out.hr_est.values, "b": np.interp(out.t, bh.t, bh.hr), "k": ((out.t - out.t.iloc[0]) // 300).astype(int)}).groupby("k").mean()
            print(f"심박 추정 vs 밴드(5분): MAE {np.abs(g.e - g.b).mean():.1f} | 상관 {g.e.corr(g.b):+.2f}")
        path = os.path.join(ROOT, "data", "own", a.session, "stage_pred.csv")
        out.to_csv(path, index=False)
        mins = out.stage_pred.value_counts() * EPOCH / 60
        print(f"[{a.session}] {len(out)}개 에폭 ({len(out) * EPOCH / 3600:.1f}시간) | 단계별 시간(분): {mins.round(0).astype(int).to_dict()}")
        if not a.start:
            y = ep.stage.map(f.LAB)
            ok = y.notna().values
            yy = y[ok].astype(int).values
            print(f"밴드와 비교(Light/Deep/REM): 정확도 {accuracy_score(yy, pred[ok]):.3f} | κ {cohen_kappa_score(yy, pred[ok]):+.3f} | "
                  f"Deep 대 나머지 κ {cohen_kappa_score(yy == 1, pred[ok] == 1):+.3f} | REM 대 나머지 κ {cohen_kappa_score(yy == 2, pred[ok] == 2):+.3f}")
        print(f"저장: {path}")
        return
    if a.mode == "deep":
        import fit_deep_detector_v3 as dd
        import stage_opt_lib as L
        b = joblib.load(os.path.join(ROOT, "models", "sensor_deep_detector_v3.joblib"))
        pdp = b["model"].predict_proba(L.big_features(ep)[b["cols"]])[:, 1]
        pred = dd.assign(pdp, b["deep_frac"])  # 0=Light(+REM), 1=Deep
        out = pd.DataFrame({"t": ep.t, "stage_pred": np.where(pred == 1, "Deep", "Light(+REM)"), "p_deep": pdp.round(3)})
        path = os.path.join(ROOT, "data", "own", a.session, "stage_pred.csv")
        out.to_csv(path, index=False)
        mins = out.stage_pred.value_counts() * EPOCH / 60
        print(f"[{a.session}] {len(out)}개 에폭 ({len(out) * EPOCH / 3600:.1f}시간) | 단계별 시간(분): {mins.round(0).astype(int).to_dict()}")
        if not a.start:
            y = ep.stage.map(f.LAB)
            ok = y.notna().values
            yy = y[ok].astype(int).values
            print(f"밴드와 비교(Light/Deep/REM, REM은 Light로 예측): 정확도 {accuracy_score(yy, pred[ok]):.3f} | κ {cohen_kappa_score(yy, pred[ok]):+.3f} | "
                  f"Deep 대 나머지 κ {cohen_kappa_score(yy == 1, pred[ok] == 1):+.3f}")
        print(f"저장: {path}")
        return
    bundle = joblib.load(a.model)
    F = f.features(ep, bundle["time_prior"])[bundle["features"]]
    P = f.predict_models(bundle["models"], F)
    L = np.log(P + 1e-9) + bundle["bias"]
    Pb = np.exp(L) / np.exp(L).sum(1, keepdims=True)
    pred = f.viterbi(Pb, bundle["trans"], bundle["prior"]) if a.smooth else Pb.argmax(1)
    out = pd.DataFrame({"t": ep.t, "stage_pred": f.INV[pred]})
    path = os.path.join(ROOT, "data", "own", a.session, "stage_pred.csv")
    out.to_csv(path, index=False)
    mins = out.stage_pred.value_counts() * EPOCH / 60
    print(f"[{a.session}] {len(out)}개 에폭 ({len(out) * EPOCH / 3600:.1f}시간) | 단계별 시간(분): {mins.round(0).astype(int).to_dict()}")
    if not a.start:
        y = ep.stage.map(f.LAB)
        ok = y.notna().values
        print(f"밴드와 비교: 정확도 {accuracy_score(y[ok], pred[ok]):.3f} | κ {cohen_kappa_score(y[ok].astype(int), pred[ok]):+.3f}")
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
