"""
합성 데이터(증강)로 처음 본 밤 성능이 오르는지 시험. 12밤(2·4·5·6·7·9·10·11·12·13·14·15) 한 밤 빼기, 보정 부스팅과 같은 모델.
  기준 : 증강 없음
  잡음 : 학습 특징(밤 안 순위 0~1)에 가우스 잡음(σ 0.05)을 더한 복사본 2개 추가
  밤섞기: 서로 다른 두 학습 밤에서 같은 단계 에폭을 무작위로 짝지어 λ~U(0.3,0.7)로 섞은 가상 에폭을 원래 수만큼 추가
  REM증강: REM 모델 학습에서 REM 에폭끼리 사이값(SMOTE 방식)을 만들어 REM 수를 2배로
후보는 이 3개로 미리 정하고 결과를 모두 출력(골라 쓰지 않음).

결과(2026-11-11): 처음 본 밤 κ 기준 0.208 > 밤섞기 0.196 > REM증강 0.175 > 잡음 0.173 (정확도 0.501/0.493/0.480/0.478).
  세 증강 모두 기준보다 낮음 -> 미적용. 센서에 없는 REM 정보는 합성으로 만들어지지 않음.

사용법: python3 scripts/eval_synthetic_aug.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import eval_radar_wifi_fusion as FU  # noqa: E402
import fit_stage_to_band as f  # noqa: E402
import fit_three_stage as T  # noqa: E402
import predict_stage_from_sensor as P  # noqa: E402
import rem_phase_features as R  # noqa: E402
import stage_calib_v2 as V2  # noqa: E402
import stage_opt_lib as L  # noqa: E402
import wifi_stage_features as W  # noqa: E402

EXTRA = ["M01_night12", "M01_night13", "M01_night14", "M01_night15"]
RNG = np.random.default_rng(0)


def load():
    D = V2.load_all()
    PH = R.load_phase()
    for s in EXTRA:
        ep, _ = P.table_from_mm(s, None, None)
        D[s] = {"y": ep.stage.map(f.LAB).values, "B": L.big_features(ep).add_prefix("B_").reset_index(drop=True),
                "P": T.phase_block(R.feats_at(ep.t.values, PH)).reset_index(drop=True),
                "W": FU.wifi_block(W.cached(s)).reset_index(drop=True)}
    return D, V2.DEV + V2.TEST + EXTRA


def X_of(D, s):
    return pd.concat([D[s]["B"], D[s]["P"], D[s]["W"]], axis=1)


def gbm():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, random_state=0)


def noise(X, y, groups):
    Xs = [X] + [np.clip(X + RNG.normal(0, 0.05, X.shape), 0, 1) for _ in range(2)]
    return np.vstack(Xs), np.concatenate([y] * 3)


def mix_nights(X, y, groups):
    nx, ny = [X], [y]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        a = RNG.choice(idx, len(idx))
        b = RNG.choice(idx, len(idx))
        ok = groups[a] != groups[b]
        a, b = a[ok], b[ok]
        lam = RNG.uniform(0.3, 0.7, (len(a), 1))
        nx.append(lam * X[a] + (1 - lam) * X[b])
        ny.append(np.full(len(a), c))
    return np.vstack(nx), np.concatenate(ny)


def smote_rem(X, y, groups):
    pos = np.where(y == 1)[0]
    a, b = RNG.choice(pos, len(pos)), RNG.choice(pos, len(pos))
    lam = RNG.uniform(0, 1, (len(pos), 1))
    return np.vstack([X, lam * X[a] + (1 - lam) * X[b]]), np.concatenate([y, np.ones(len(pos), int)])


def fit_pred(D, tr, te, aug):
    ok = {s: ~np.isnan(D[s]["y"]) for s in tr}
    Xd = np.vstack([X_of(D, s).values[ok[s]] for s in tr])
    yd = np.concatenate([(D[s]["y"][ok[s]] == 1).astype(int) for s in tr])
    gd = np.concatenate([np.full(ok[s].sum(), i) for i, s in enumerate(tr)])
    nd = {s: ok[s] & (D[s]["y"] != 1) for s in tr}
    Xr = np.vstack([X_of(D, s).values[nd[s]] for s in tr])
    yr = np.concatenate([(D[s]["y"][nd[s]] == 2).astype(int) for s in tr])
    gr = np.concatenate([np.full(nd[s].sum(), i) for i, s in enumerate(tr)])
    if aug == "잡음":
        Xd, yd = noise(Xd, yd, gd)
        Xr, yr = noise(Xr, yr, gr)
    elif aug == "밤섞기":
        Xd, yd = mix_nights(Xd, yd, gd)
        Xr, yr = mix_nights(Xr, yr, gr)
    elif aug == "REM증강":
        Xr, yr = smote_rem(Xr, yr, gr)
    md, mr = gbm().fit(Xd, yd), gbm().fit(Xr, yr)
    Xt = X_of(D, te).values
    pdp = md.predict_proba(Xt)[:, 1]
    prem = pd.Series(mr.predict_proba(Xt)[:, 1]).rolling(20, min_periods=1, center=True).mean().values
    return FU.assign(FU.rank(pdp), FU.rank(prem))


def main():
    D, N = load()
    for aug in ("기준", "잡음", "밤섞기", "REM증강"):
        ys, ps, per = [], [], []
        for te in N:
            p = fit_pred(D, [s for s in N if s != te], te, aug)
            y = D[te]["y"]
            m = ~np.isnan(y)
            ys.append(y[m].astype(int))
            ps.append(p[m])
            per.append(round(cohen_kappa_score(ys[-1], ps[-1]), 2))
        y, p = np.concatenate(ys), np.concatenate(ps)
        print(f"{aug:<6} 처음 본 밤 정확도 {accuracy_score(y, p):.3f} κ {cohen_kappa_score(y, p):+.3f} Deep F1 {f1_score(y == 1, p == 1):.2f} "
              f"REM F1 {f1_score(y == 2, p == 2):.2f} Light F1 {f1_score(y == 0, p == 0):.2f} | 밤별 κ {per}", flush=True)


if __name__ == "__main__":
    main()
