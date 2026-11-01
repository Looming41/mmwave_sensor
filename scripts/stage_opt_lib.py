"""
수면단계 보정 최적화용 공용 함수: 에폭 표/확장 특징/중첩 선택/평가.
특징은 모두 '밤 안 백분위 순위'로 정규화(밤·설치·사람 기준 제거). 평가는 한 밤 빼기(LONO)이고 특징 선택은 학습 밤 안에서만 한다.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
import fit_stage_to_band as f  # noqa: E402

EPOCH = 30
WINS = (10, 20, 40, 80, 120)  # 에폭 수(5, 10, 20, 40, 60분)


def load_nights(sessions):
    D = {}
    for s in sessions:
        ep = f.epoch_table(s)
        ep = ep[ep.stage.isin(f.LAB)].reset_index(drop=True)
        D[s] = (ep, ep.stage.map(f.LAB).values)
    return D


def quiet_run_len(q):
    """연속으로 q(조용함)=True인 구간의 길이를 각 에폭에 채움."""
    out = np.zeros(len(q))
    i = 0
    while i < len(q):
        if q[i]:
            j = i
            while j < len(q) and q[j]:
                j += 1
            out[i:j] = j - i
            i = j
        else:
            i += 1
    return out


def big_features(ep):
    b = ep[["dstd", "drange", "njump", "dmed", "pres", "hv", "bv", "hr", "rr"]].copy()
    b["hr"] = b.hr.ffill().bfill()
    b["rr"] = b.rr.ffill().bfill()
    b = b.fillna(0)
    q = (b.njump.values <= 1)
    b["qrun"] = quiet_run_len(q)
    b["quiet"] = q.astype(float)
    out = {}
    for w in WINS:
        for c in ("dstd", "drange", "njump", "pres", "hv", "bv", "quiet"):
            out[f"{c}_c{w}"] = b[c].rolling(w, min_periods=1, center=True).mean()
        out[f"dstd_max{w}"] = b.dstd.rolling(w, min_periods=1, center=True).max()
        out[f"dstd_q90_{w}"] = b.dstd.rolling(w, min_periods=1, center=True).quantile(0.9)
        out[f"dstd_q50_{w}"] = b.dstd.rolling(w, min_periods=1, center=True).median()
        out[f"dstd_sd{w}"] = b.dstd.rolling(w, min_periods=2, center=True).std().fillna(0)
        out[f"qrun_max{w}"] = b.qrun.rolling(w, min_periods=1, center=True).max()
        out[f"qrun_mean{w}"] = b.qrun.rolling(w, min_periods=1, center=True).mean()
        out[f"dmed_sd{w}"] = b.dmed.rolling(w, min_periods=2, center=True).std().fillna(0)
        out[f"dmed_rng{w}"] = b.dmed.rolling(w, min_periods=1, center=True).max() - b.dmed.rolling(w, min_periods=1, center=True).min()
        for c in ("hr", "rr"):
            out[f"{c}_sd{w}"] = b[c].rolling(w, min_periods=2, center=True).std().fillna(0)
    for w in (40, 80):  # 앞/뒤 비대칭 구간(조용함이 시작/끝나는 지점 포착)
        for c in ("dstd", "njump"):
            past = b[c].rolling(w, min_periods=1).mean()
            fut = b[c][::-1].rolling(w, min_periods=1).mean()[::-1]
            out[f"{c}_past{w}"] = past
            out[f"{c}_fut{w}"] = fut
            out[f"{c}_diff{w}"] = fut - past
    return pd.DataFrame(out).rank(pct=True)


def consistent_features(feats, ys, tr, thr=0.62, max_k=10, target=1):
    """학습 밤들에서 모두 같은 방향으로 AUC가 thr 이상(또는 1-thr 이하)인 특징을 일관성 순으로 선택 (평가 밤은 사용하지 않음)."""
    cols = feats[tr[0]].columns
    sc = []
    for c in cols:
        a = np.array([roc_auc_score(ys[s] == target, feats[s][c].values) for s in tr])
        d = np.abs(a - 0.5)
        if np.all(a > thr) or np.all(a < 1 - thr):
            sc.append((d.min(), c))
    sc.sort(reverse=True)
    return [c for _, c in sc[:max_k]]


def corr_prune(feats, tr, cols, rho=0.9):
    """서로 상관이 너무 높은 특징은 하나만 남긴다(과적합/다중공선성 완화)."""
    X = pd.concat([feats[s][cols] for s in tr])
    keep = []
    for c in cols:
        if all(abs(np.corrcoef(X[c], X[k])[0, 1]) < rho for k in keep):
            keep.append(c)
    return keep


def still_curve(ep):
    """모델 없이 쓰는 '조용함' 곡선: 40분 평균 거리 흔들림의 밤 안 순위를 뒤집은 값(1=가장 조용)."""
    d = ep.dstd.fillna(0).rolling(80, min_periods=1, center=True).mean()
    return 1 - d.rank(pct=True).values


def structure_features(ep, thr=0.65, min_block=6):
    """조용함 곡선의 구조(조용한 블록 사이 간격, 마지막 블록 이후 경과 시간 등) + 밤 경과 위치. REM vs Light 구분용."""
    s = still_curve(ep)
    n = len(s)
    still = s >= thr
    # 짧은 블록 제거
    blocks = []
    i = 0
    while i < n:
        if still[i]:
            j = i
            while j < n and still[j]:
                j += 1
            if j - i >= min_block:
                blocks.append((i, j))
            i = j
        else:
            i += 1
    since = np.full(n, 360.0)
    until = np.full(n, 360.0)
    gap_len = np.zeros(n)
    gap_pos = np.zeros(n)
    prev_end = None
    for k in range(len(blocks) + 1):
        a = blocks[k - 1][1] if k > 0 else 0
        b = blocks[k][0] if k < len(blocks) else n
        for t in range(a, b):
            since[t] = (t - a) / 2 if k > 0 else 360.0
            until[t] = (b - t) / 2 if k < len(blocks) else 360.0
            gap_len[t] = (b - a) / 2
            gap_pos[t] = (t - a) / max(b - a, 1)
    out = {"since_block": np.minimum(since, 180), "until_block": np.minimum(until, 180), "gap_len": np.minimum(gap_len, 180),
           "gap_pos": gap_pos, "frac": ep.frac.values}
    for off in (-120, -80, -40, 40, 80, 120):
        out[f"s_off{off}"] = pd.Series(s).shift(-off, fill_value=np.nan).fillna(s.mean()).values
    return pd.DataFrame(out)
