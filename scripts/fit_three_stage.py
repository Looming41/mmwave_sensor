"""
3단계(Light/Deep/REM) 센서 보정 실험. 2단 구조:
  1) Deep: v3 검출기(97 특징, L2 로지스틱), 상위 DEEP_FRAC 에폭을 Deep
  2) REM : Deep이 아닌 에폭 중 REM 점수 상위 REM_FRAC를 REM. REM 점수 모델 후보:
       T  = 밤 안 시각(후반일수록 REM 많음)
       S  = 수면 주기 구조(1단계 p_deep의 앞뒤 흐름: Deep 블록 사이/직후)
       B  = 내장 값 97 특징(거리 흔들림 등)
       P  = 원본 위상 특징(호흡 불규칙성, 심박대역, 미세 움직임; 2·4·5일차만)
     조합마다 L2 로지스틱(C는 학습 밤 안 교차 AUC로 선택), 한 밤 빼기 평가.
기준선: REM을 전혀 예측하지 않는 v3(REM->Light). 3단계 κ가 이보다 높아야 의미 있음.

결과(2026-10-28, 위상 있는 3밤 2·4·5일차 한 밤 빼기): 기준 κ 0.174 -> 최종 설정 κ 0.230 (밤별 0.275/0.214/0.189),
  매크로 F1 0.376 -> 0.468, REM F1 0 -> 0.276, REM AUC 0.65/0.62/0.84. 설정 약 20개를 비교해 고른 값이라 낙관 편향 있음 -> 새 밤 재검증 필요.
6일차(2026-10-29, 학습에 안 쓴 새 밤, 레이더 유효 03:44~07:10): v1(3밤) 그대로 κ 0.174, Deep F1 0.55, REM F1 0.15(실패).
  6일차 포함 위상 있는 4밤 한 밤 빼기: P κ 0.202(기준 0.174). 비율 재검토(밴드 5밤 평균 Deep 0.31, 비Deep 중 REM 0.33)는 κ 0.185~0.194로 더 낮아 0.35/0.28 유지.
  --save 재학습: 2·4·5·6일차 (이전 3밤 모델은 models/sensor_three_stage_v1_3night.joblib).
7일차(2026-10-30, 새 밤): 4밤 모델 그대로 κ 0.198, Deep F1 0.48, REM F1 0.35. 위상 있는 5밤 한 밤 빼기 P κ 0.204(기준 0.169), REM F1 0.309.
  --save 재학습: 2·4·5·6·7일차 (4밤 모델은 models/sensor_three_stage_v1_4night.joblib).
8일차: 레이더 놓침 44%로 학습 제외(재실 80% 미만 밤은 제외 기준). 9일차(11-01, 레이더 위치 조정 후 재실 99%, 새 밤): 5밤 모델 κ 0.342, 정확도 0.586, Deep F1 0.67, REM F1 0.37.
  위상 있는 6밤(2·4·5·6·7·9) 한 밤 빼기 P κ 0.217(기준 0.184), REM F1 0.306. --save 재학습: 2·4·5·6·7·9일차 (5밤 모델은 models/sensor_three_stage_v1_5night.joblib).
최종 설정(--save): Deep = 내장 97 + 위상 특징, REM = 위상 특징, REM 점수 10분(20에폭) 평활, Deep 0.35 / 비Deep 중 REM 0.28.

사용법: python3 scripts/fit_three_stage.py [--rem-frac 0.28]
        python3 scripts/fit_three_stage.py --save   (최종 모델을 위상 있는 밤 전부로 학습해 models/sensor_three_stage_v1.joblib 저장)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
import fit_deep_detector_v3 as V  # noqa: E402
import rem_phase_features as R  # noqa: E402
import stage_opt_lib as L  # noqa: E402

CS = (1e-4, 1e-3, 1e-2, 1e-1)
PH_WINS = (5, 10, 20, 40)
REM_SMOOTH = 20  # 에폭(10분)
FINAL_REM_FRAC = 0.28


def phase_block(F):
    cols = [c for c in F.columns if c not in ("t", "stage")]
    x = F[cols].copy()
    x.loc[x.ph_valid < 0.7, [c for c in cols if c != "ph_valid"]] = np.nan
    x = x.ffill().bfill().fillna(0)
    out = {}
    for w in PH_WINS:
        for c in cols:
            out[f"P_{c}_m{w}"] = x[c].rolling(w, min_periods=1, center=True).mean()
            out[f"P_{c}_s{w}"] = x[c].rolling(w, min_periods=2, center=True).std().fillna(0)
    return pd.DataFrame(out).rank(pct=True)


def struct_block(pd_, n):
    s = pd.Series(pd_).rank(pct=True)
    out = {"T_frac": np.arange(n) / n, "T_frac2": (np.arange(n) / n) ** 2}
    for w in (10, 20, 40, 80):
        out[f"S_c{w}"] = s.rolling(w, min_periods=1, center=True).mean()
        out[f"S_past{w}"] = s.rolling(w, min_periods=1).mean()
        out[f"S_fut{w}"] = s[::-1].rolling(w, min_periods=1).mean()[::-1]
        out[f"S_diff{w}"] = out[f"S_fut{w}"] - out[f"S_past{w}"]
    # 마지막 Deep 성향 정점 이후 경과(에폭)
    hi = (s.rolling(20, min_periods=1, center=True).mean() > 0.6).values
    since = np.zeros(n)
    last = -10 ** 6
    for i in range(n):
        if hi[i]:
            last = i
        since[i] = min(i - last, 400)
    out["S_since"] = since / 400
    return pd.DataFrame(out)


def pick_C(X, Y, M, tr):
    if len(tr) < 2:
        return 1e-3
    best = None
    for C in CS:
        aucs = []
        for a in tr:
            for b in tr:
                if a == b:
                    continue
                m = LogisticRegression(C=C, max_iter=5000).fit(X[a][M[a]], Y[a][M[a]] == 2)
                aucs.append(roc_auc_score(Y[b][M[b]] == 2, m.predict_proba(X[b][M[b]])[:, 1]))
        if best is None or np.mean(aucs) > best[0]:
            best = (np.mean(aucs), C)
    return best[1]


def predict_three(bundle, ep, phase_feats):
    """저장된 모델로 0=Light, 1=Deep, 2=REM 예측과 p_deep, p_rem 반환."""
    P = phase_block(phase_feats.reindex(columns=bundle["phase_raw_cols"] + ["t"]))
    Xd = pd.concat([L.big_features(ep).add_prefix("B_"), P], axis=1).reset_index(drop=True)[bundle["deep_cols"]]
    pdp = bundle["deep"].predict_proba(Xd)[:, 1]
    prem = bundle["rem"].predict_proba(P.reset_index(drop=True)[bundle["rem_cols"]])[:, 1]
    prem = pd.Series(prem).rolling(bundle["rem_smooth"], min_periods=1, center=True).mean().values
    pred = V.assign(pdp, bundle["deep_frac"])
    nd = np.where(pred == 0)[0]
    pred[nd[np.argsort(-prem[nd])[:int(bundle["rem_frac"] * len(nd))]]] = 2
    return pred, pdp, prem


def save_final(sessions):
    import joblib
    D = L.load_nights(sessions)
    Y = {s: D[s][1] for s in sessions}
    raw = {s: pd.read_csv(os.path.join(R.ROOT, "data", "own", s, "phase_feats.csv")) for s in sessions}
    raw_cols = sorted(set.intersection(*[set(c for c in raw[s].columns if c not in ("t", "stage")) for s in sessions]))
    P = {s: phase_block(raw[s][raw_cols + ["t"]]) for s in sessions}
    Xd = {s: pd.concat([L.big_features(D[s][0]).add_prefix("B_"), P[s]], axis=1).reset_index(drop=True) for s in sessions}
    allm = {s: np.ones(len(Y[s]), bool) for s in sessions}
    nd = {s: Y[s] != 1 for s in sessions}

    def best_C(X, target, M):
        best = None
        for C in CS:
            au = [roc_auc_score(Y[b][M[b]] == target, LogisticRegression(C=C, max_iter=5000).fit(X[a][M[a]], Y[a][M[a]] == target)
                                .predict_proba(X[b][M[b]])[:, 1]) for a in sessions for b in sessions if a != b]
            if best is None or np.mean(au) > best[0]:
                best = (np.mean(au), C)
        return best[1]

    def fit(X, target, M):
        C = best_C(X, target, M)
        return LogisticRegression(C=C, max_iter=5000).fit(pd.concat([X[s][M[s]] for s in sessions]),
                                                          np.concatenate([Y[s][M[s]] == target for s in sessions])), C

    deep, Cd = fit(Xd, 1, allm)
    rem, Cr = fit(P, 2, nd)
    out = os.path.join(R.ROOT, "models", "sensor_three_stage_v1.joblib")
    joblib.dump({"deep": deep, "rem": rem, "deep_cols": list(Xd[sessions[0]].columns), "rem_cols": list(P[sessions[0]].columns),
                 "phase_raw_cols": raw_cols, "deep_frac": V.FIXED_FRAC, "rem_frac": FINAL_REM_FRAC, "rem_smooth": REM_SMOOTH,
                 "sessions": sessions, "version": 1,
                 "note": "3밤(2·4·5) 한 밤 빼기 3단계 κ 0.230(기준 0.174). 설정 선택 낙관 편향 있음. 원본 위상 로그 필요."}, out)
    print(f"저장: {out} (Deep C={Cd:g}, REM C={Cr:g}, 학습 밤 {sessions})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rem-frac", type=float, default=0.28, help="Deep이 아닌 에폭 중 REM 비율(밴드 평균 REM≈18%/비Deep≈65%)")
    ap.add_argument("--sessions", nargs="+", default=["M01_night1", "M01_night2", "M01_night4", "M01_night5"])
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    if a.save:
        ses = [s for s in a.sessions if os.path.exists(os.path.join(R.ROOT, "data", "own", s, "phase_feats.csv"))
               and pd.read_csv(os.path.join(R.ROOT, "data", "own", s, "phase_feats.csv")).ph_valid.mean() > 0.3]
        save_final(ses)
        return
    S = a.sessions
    D = L.load_nights(S)
    FE = {s: L.big_features(D[s][0]) for s in S}
    Y = {s: D[s][1] for s in S}
    cols = list(FE[S[0]].columns)

    # 1단계: 한 밤 빼기 p_deep (평가 밤), 학습 밤들의 p_deep은 그 밤을 뺀 모델로(내부 교차) 만들어 누설 방지
    def deep_oof(te, pool):
        tr = [s for s in pool if s != te]
        C = V.select_C(FE, Y, tr, cols)
        return V.fit_lr(FE, Y, tr, C, cols).predict_proba(FE[te][cols])[:, 1]

    PH = {}
    for s in S:
        p = os.path.join(R.ROOT, "data", "own", s, "phase_feats.csv")
        if os.path.exists(p):
            F = pd.read_csv(p)
            if len(F) == len(Y[s]) and F.ph_valid.mean() > 0.3:
                PH[s] = phase_block(F)
    print("위상 특징 있는 밤:", list(PH))

    sets = {"T": ["T"], "S": ["S", "T"], "B": ["B"], "S+B": ["S", "T", "B"], "P": ["P"], "S+P": ["S", "T", "P"], "S+B+P": ["S", "T", "B", "P"]}
    res = {k: ([], []) for k in ["기준(REM 없음)"] + list(sets)}
    rows = []
    for te in S:
        tr = [s for s in S if s != te]
        pdeep_te = deep_oof(te, S)
        pdeep_tr = {s: deep_oof(s, tr) for s in tr}  # 평가 밤을 전혀 안 본 p_deep
        deep_te = V.assign(pdeep_te, V.FIXED_FRAC)
        base = deep_te.copy()
        res["기준(REM 없음)"][0].append(Y[te]); res["기준(REM 없음)"][1].append(base)
        line = f"{te}: 기준 κ {cohen_kappa_score(Y[te], base):+.3f}"

        def blocks(s, pdp):
            n = len(Y[s])
            st = struct_block(pdp, n)
            return {"T": st[["T_frac", "T_frac2"]], "S": st.drop(columns=["T_frac", "T_frac2"]),
                    "B": FE[s].add_prefix("B_"), "P": PH.get(s)}

        BT = {s: blocks(s, pdeep_tr[s]) for s in tr}
        BE = blocks(te, pdeep_te)
        for name, parts in sets.items():
            if "P" in parts and (te not in PH or sum(s in PH for s in tr) < 2):
                line += f" | {name} -"
                continue
            trs = [s for s in tr if ("P" not in parts or s in PH)]
            X = {s: pd.concat([BT[s][p] for p in parts], axis=1).reset_index(drop=True) for s in trs}
            M = {s: Y[s] != 1 for s in trs}  # REM 모델은 Deep 아닌 에폭으로 학습
            C = pick_C(X, Y, M, trs)
            Xtr = pd.concat([X[s][M[s]] for s in trs])
            ytr = np.concatenate([Y[s][M[s]] == 2 for s in trs])
            mdl = LogisticRegression(C=C, max_iter=5000).fit(Xtr, ytr)
            Xte = pd.concat([BE[p] for p in parts], axis=1).reset_index(drop=True)
            prem = mdl.predict_proba(Xte)[:, 1]
            pred = deep_te.copy()
            nd = np.where(pred == 0)[0]
            pick = nd[np.argsort(-prem[nd])[:int(a.rem_frac * len(nd))]]
            pred[pick] = 2
            nm = Y[te] != 1
            auc = roc_auc_score(Y[te][nm] == 2, prem[nm])
            res[name][0].append(Y[te]); res[name][1].append(pred)
            line += f" | {name} κ {cohen_kappa_score(Y[te], pred):+.3f} (REM AUC {auc:.2f})"
            rows.append((te, name, auc))
        print(line, flush=True)
    print()
    for name, (ys, ps) in res.items():
        if not ys:
            continue
        y, p = np.concatenate(ys), np.concatenate(ps)
        nights = len(ys)
        print(f"합산 {name:<14} 밤 {nights} | 3단계 κ {cohen_kappa_score(y, p):+.3f} | 정확도 {accuracy_score(y, p):.3f} | "
              f"매크로 F1 {f1_score(y, p, average='macro'):.3f} | REM F1 {f1_score(y == 2, p == 2):.3f}")


if __name__ == "__main__":
    main()
