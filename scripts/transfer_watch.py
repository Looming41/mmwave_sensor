"""
공개 데이터 전이학습: 손목 기기(심박 + 움직임) 수면 데이터로 3단계(Light/Deep/REM) 모델을 먼저 학습한 뒤 우리 레이더 밤에 적용한다.
  외부 데이터: PhysioNet sleep-accel(Walch 2019, Apple Watch 심박·가속도 + PSG 라벨, 31밤)  ~/datasets/walch
               (+ 있으면) PhysioNet bidsleep(Apple Watch 심박, 전문가 라벨, 다중 밤)       ~/datasets/bidsleep/data  (움직임 없음 -> 심박 전용 모델)
  공통 특징(두 영역 모두 밤 안 순위로 정규화해 기기 차이를 줄임):
    움직임  손목: 30초 가속도 크기 표준편차 / 레이더: 원본 위상 움직임(mv_p95, 없으면 거리 표준편차)
    심박    손목: PPG 심박 / 레이더: 내장 심박(유효 에폭만, 나머지 앞값 채움)
    각각 1·5·10·20에폭 평균·최대(움직임), 평균·표준편차(심박), 마지막 큰 움직임 뒤 경과 에폭, 밤 경과 비율
  평가(우리 16밤, 밴드 라벨): 외부 모델은 우리 데이터를 전혀 안 봄.
    ext        외부 모델 확률만으로 고정 비율 배정
    v1         기존 v1 (한 밤 빼기)
    v1+ext     v1 특징 + 외부 모델 확률(Deep/REM) 추가, 한 밤 빼기
    ens        v1 순위와 ext 순위 평균
사용법: python3 scripts/transfer_watch.py
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import eval_radar_wifi_fusion as FU  # noqa: E402
import predict_stage_from_sensor as P  # noqa: E402
import rem_phase_features as R  # noqa: E402
import stage_calib_v4 as V  # noqa: E402

HOME = os.path.expanduser("~")
WALCH = glob.glob(os.path.join(HOME, "datasets", "walch", "*"))
WALCH = [d for d in WALCH if os.path.isdir(d)][0]
EXT_CACHE = os.path.join(V.ROOT, "data", "processed", "transfer_ext_feats.pkl")
RADAR_CACHE = os.path.join(V.ROOT, "data", "processed", "transfer_radar_raw.pkl")


def feats(motion, hr, n):
    """motion, hr: 에폭별 원값(np.nan 허용). 반환: 순위 정규화 특징 DataFrame."""
    m = pd.Series(motion).ffill().bfill().fillna(0)
    h = pd.Series(hr).ffill().bfill()
    h = h.fillna(h.median() if h.notna().any() else 0)
    out = {}
    mr = m.rank(pct=True)
    hrk = h.rank(pct=True)
    for w in (1, 5, 10, 20):
        out[f"m_mean{w}"] = mr.rolling(w, min_periods=1, center=True).mean()
        out[f"m_max{w}"] = mr.rolling(w, min_periods=1, center=True).max()
        out[f"h_mean{w}"] = hrk.rolling(w, min_periods=1, center=True).mean()
        if w > 1:
            out[f"h_std{w}"] = h.rolling(w, min_periods=2, center=True).std().fillna(0)
    big = (mr > 0.9).values
    since = np.zeros(n)
    c = 0
    for i in range(n):
        c = 0 if big[i] else c + 1
        since[i] = c
    out["m_since"] = np.log1p(since)
    out["frac"] = np.arange(n) / max(n - 1, 1)
    F = pd.DataFrame(out)
    for k in [c for c in F.columns if c.startswith("h_std")]:
        F[k] = F[k].rank(pct=True)
    return F


def walch_nights():
    lab = {"0": np.nan, "1": 0, "2": 0, "3": 1, "4": 1, "5": 2}  # 0=Light 1=Deep 2=REM (각성/미표기 제외)
    out = []
    for lf in sorted(glob.glob(os.path.join(WALCH, "labels", "*_labeled_sleep.txt"))):
        sid = os.path.basename(lf).split("_")[0]
        L = pd.read_csv(lf, sep=" ", header=None, names=["t", "s"])
        H = pd.read_csv(os.path.join(WALCH, "heart_rate", f"{sid}_heartrate.txt"), header=None, names=["t", "hr"])
        M = pd.read_csv(os.path.join(WALCH, "motion", f"{sid}_acceleration.txt"), sep=" ", header=None, names=["t", "x", "y", "z"])
        M = M[(M.t >= L.t.min()) & (M.t < L.t.max() + 30)]
        M["mag"] = np.sqrt(M.x ** 2 + M.y ** 2 + M.z ** 2)
        e = ((M.t - L.t.min()) // 30).astype(int)
        mot = M.groupby(e).mag.std().reindex(range(len(L))).values
        H = H[(H.t >= L.t.min()) & (H.t < L.t.max() + 30)]
        hr = H.groupby(((H.t - L.t.min()) // 30).astype(int)).hr.mean().reindex(range(len(L))).values
        y = L.s.astype(str).map(lab).values.astype(float)
        out.append((f"walch{sid}", feats(mot, hr, len(L)), y))
    return out


def bid_nights():
    import scipy.io as sio
    out = []
    for d in sorted(glob.glob(os.path.join(HOME, "datasets", "bidsleep", "data", "*", "*"))):
        try:
            m = sio.loadmat(os.path.join(d, "labels.mat"))
            H = pd.read_csv(os.path.join(d, "hr.csv"), header=None, names=["t", "hr"])
        except Exception:
            continue
        ex = m["expert_label"].ravel().astype(float)
        t0 = pd.Timestamp(str(m["recStart"][0])).tz_localize(None)
        # hr.csv 시각은 유닉스 초(UTC). recStart는 현지 시각 -> 첫 심박 시각을 기준으로 정렬
        start = H.t.min()
        hr = H.groupby(((H.t - start) // 30).astype(int)).hr.mean().reindex(range(len(ex))).values
        y = pd.Series(ex).map({0: np.nan, 1: 0, 2: 0, 3: 1, 4: 2}).values.astype(float)
        if np.isnan(hr).mean() > 0.5 or np.nansum(y >= 0) < 300:
            continue
        out.append((f"bid{d[-12:]}", feats(np.full(len(ex), np.nan), hr, len(ex)), y))
        _ = t0
    return out


def radar_raw():
    if os.path.exists(RADAR_CACHE):
        return pd.read_pickle(RADAR_CACHE)
    PH = R.load_phase()
    out = {}
    for s in V.NIGHTS:
        ep, _ = P.table_from_mm(s, None, None)
        ph = R.feats_at(ep.t.values, PH)
        mot = ph["mv_p95"].values if "mv_p95" in ph else np.full(len(ep), np.nan)
        mot = np.where(np.isnan(mot), ep.dstd.values, mot)
        hr = np.where(ep.hr.values > 0, ep.hr.values, np.nan)
        out[s] = (mot, hr, len(ep))
        print(f"{s}: 에폭 {len(ep)}, 위상 움직임 유효 {np.mean(~np.isnan(ph['mv_p95'].values)):.0%}, 심박 유효 {np.mean(~np.isnan(hr)):.0%}", flush=True)
    pd.to_pickle(out, RADAR_CACHE)
    return out


def fit_ext(nights, cols):
    X = pd.concat([F[cols][~np.isnan(y)] for _, F, y in nights])
    Y = np.concatenate([y[~np.isnan(y)] for _, _, y in nights])
    gb = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=100, random_state=0)
    md = gb().fit(X, Y == 1)
    nd = Y != 1
    mr = gb().fit(X[nd], Y[nd] == 2)
    return md, mr


def ext_lono(nights, cols):
    """외부 데이터 안에서 한 밤 빼기 κ (외부 모델이 원래 영역에서 얼마나 되는지 참고용)."""
    ks = []
    for i in range(0, len(nights), max(1, len(nights) // 10)):
        md, mr = fit_ext(nights[:i] + nights[i + 1:], cols)
        _, F, y = nights[i]
        m = ~np.isnan(y)
        p = FU.assign(FU.rank(md.predict_proba(F[cols])[:, 1]), FU.rank(V.smooth(mr.predict_proba(F[cols])[:, 1], 20)))
        ks.append(cohen_kappa_score(y[m].astype(int), p[m]))
    return np.mean(ks)


def main():
    if os.path.exists(EXT_CACHE):
        W, B = pd.read_pickle(EXT_CACHE)
    else:
        W = walch_nights()
        B = bid_nights()
        pd.to_pickle((W, B), EXT_CACHE)
    print(f"외부 밤: Walch {len(W)}밤(심박+움직임), bidsleep {len(B)}밤(심박만)")
    all_cols = list(W[0][1].columns)
    hr_cols = [c for c in all_cols if c.startswith("h_") or c == "frac"]
    print(f"외부 데이터 안 한 밤 빼기 κ: Walch 심박+움직임 {ext_lono(W, all_cols):+.3f}"
          + (f", bidsleep 심박만 {ext_lono(B, hr_cols):+.3f}" if B else ""), flush=True)

    D = V.load()
    raw = radar_raw()
    RF = {s: feats(*raw[s]) for s in V.NIGHTS}
    models = {"ext_W": fit_ext(W, all_cols), "ext_Wm": fit_ext(W, [c for c in all_cols if not c.startswith("h_")])}
    if B:
        models["ext_B"] = fit_ext(B, hr_cols)
    colsets = {"ext_W": all_cols, "ext_Wm": [c for c in all_cols if not c.startswith("h_")], "ext_B": hr_cols}
    E = {}
    for k, (md, mr) in models.items():
        E[k] = {s: (md.predict_proba(RF[s][colsets[k]])[:, 1], mr.predict_proba(RF[s][colsets[k]])[:, 1]) for s in V.NIGHTS}

    names = ["v1"] + [f"{k}" for k in E] + [f"v1+{k}" for k in E] + [f"ens_{k}" for k in E]
    res = {n: ([], []) for n in names}
    auc = {k: ([], []) for k in E}
    for te in V.NIGHTS:
        tr = [s for s in V.NIGHTS if s != te]
        y = D[te]["y"]
        m = ~np.isnan(y)
        v1 = V.fit_pair(D, tr, "v1")(te)
        sc = {"v1": (FU.rank(v1[0]), FU.rank(V.smooth(v1[1], 20)))}
        for k in E:
            pd_, pr_ = E[k][te]
            sc[k] = (FU.rank(pd_), FU.rank(V.smooth(pr_, 20)))
            sc[f"ens_{k}"] = ((sc["v1"][0] + sc[k][0]) / 2, (sc["v1"][1] + sc[k][1]) / 2)
            # 스태킹: v1 특징 + 외부 확률 2개
            for s in V.NIGHTS:
                D[s]["E"] = pd.DataFrame({"e_deep": FU.rank(E[k][s][0]), "e_rem": FU.rank(V.smooth(E[k][s][1], 20))})
            ok = {s: ~np.isnan(D[s]["y"]) for s in tr}
            nd = {s: ok[s] & (D[s]["y"] != 1) for s in tr}
            md = LogisticRegression(C=1e-4, max_iter=5000).fit(pd.concat([V.X(D, s, ["B", "P", "E"])[ok[s]] for s in tr]),
                                                               np.concatenate([D[s]["y"][ok[s]] == 1 for s in tr]))
            mr = LogisticRegression(C=1e-2, max_iter=5000).fit(pd.concat([V.X(D, s, ["P", "E"])[nd[s]] for s in tr]),
                                                               np.concatenate([D[s]["y"][nd[s]] == 2 for s in tr]))
            sc[f"v1+{k}"] = (FU.rank(md.predict_proba(V.X(D, te, ["B", "P", "E"]))[:, 1]),
                             FU.rank(V.smooth(mr.predict_proba(V.X(D, te, ["P", "E"]))[:, 1], 20)))
            yy = y[m]
            auc[k][0].append(roc_auc_score(yy == 1, pd_[m]))
            ndm = m & (y != 1)
            auc[k][1].append(roc_auc_score(y[ndm] == 2, V.smooth(pr_, 20)[ndm]))
        line = f"{te:<12}"
        for n in names:
            p = FU.assign(*sc[n])
            res[n][0].append(y[m].astype(int))
            res[n][1].append(p[m])
            line += f" {n} {cohen_kappa_score(y[m].astype(int), p[m]):+.3f}"
        print(line, flush=True)
    print()
    for k in auc:
        print(f"{k} 우리 밤 AUC: Deep {np.mean(auc[k][0]):.2f} (밤별 {np.round(auc[k][0], 2)}), REM {np.mean(auc[k][1]):.2f}")
    for n in names:
        ys, ps = res[n]
        a, b = np.concatenate(ys), np.concatenate(ps)
        per = [cohen_kappa_score(u, v) for u, v in zip(ys, ps)]
        print(f"{n:<12} 합산 κ {cohen_kappa_score(a, b):+.3f} 밤평균 {np.mean(per):+.3f} (최저 {min(per):+.3f}) 정확도 {accuracy_score(a, b):.3f} "
              f"Deep F1 {f1_score(a == 1, b == 1):.2f} REM F1 {f1_score(a == 2, b == 2):.2f}")


if __name__ == "__main__":
    main()
