"""
합성 밤 생성 + 밴드 앱과 같은 구성의 그래프(요약/단계 그래프/단계별 시간/심박/레이더 움직임)로 실제 밤과 나란히 비교.
  단계 흐름: 16밤 밴드 기록의 단계 지속시간·다음 단계 확률(밤 초/중/후반 별)로 세미마르코프 생성
  심박: 밴드 심박의 밤 평균 분포 + 단계별 차이 + 밤 경과 추세 + AR(1) 잡음
  레이더 움직임: 조건부 VAE(eval_synth_tsgm과 같은 구조)로 단계에 맞는 레이더 특징 창 생성 -> 움직임 특징 1개 표시
출력: data/processed/synth_nights.png (합성임을 모든 패널에 표시)
실행: python3 scripts/synth_night_viz.py [seed]
"""
import os
import sys
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import eval_synth_tsgm as ES  # noqa: E402
import stage_calib_v4 as V  # noqa: E402

N = V.NIGHTS
ST = ["Deep", "Light", "REM", "Wake"]
LEVEL = {"Deep": 0, "Light": 1, "REM": 2, "Wake": 3}
COL = {"Deep": "#2B2FB8", "Light": "#3B82F6", "REM": "#6FCBF7", "Wake": "#F5A524"}
MOVE = "B_dstd_q90_10"
OUT = os.path.join(V.ROOT, "data", "processed", "synth_nights.png")
for f in font_manager.findSystemFonts():
    if "NanumSquare" in f or "NotoSansCJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = ["NanumSquare", "Noto Sans CJK KR", "Noto Sans CJK TC", "DejaVu Sans"]


def band_epochs(s):
    d = os.path.join(V.ROOT, "data", "own", s, "ref")
    st = pd.read_csv(os.path.join(d, "band_stage_digitized.csv")).sort_values("t")
    t = np.arange(st.t.iloc[0], st.t.iloc[-1], 30.0)
    k = np.searchsorted(st.t.values, t, side="right") - 1
    hr = pd.read_csv(os.path.join(d, "band_hr_digitized.csv")).sort_values("t")
    return t, st.stage.values[k], hr


def bouts(lab):
    out, i = [], 0
    while i < len(lab):
        j = i
        while j < len(lab) and lab[j] == lab[i]:
            j += 1
        out.append((lab[i], j - i, i / len(lab)))
        i = j
    return out


def learn(R):
    dur = {(s, p): [] for s in ST for p in range(3)}
    trans = {(s, p): np.ones(4) * 0.1 for s in ST for p in range(3)}
    for t, lab, _ in R.values():
        b = bouts(lab)
        for (s, d, fr), nxt in zip(b, b[1:] + [None]):
            p = min(int(fr * 3), 2)
            dur[(s, p)].append(d)
            if nxt:
                trans[(s, p)][ST.index(nxt[0])] += 1
    for k in trans:
        trans[k][ST.index(k[0])] = 0
        trans[k] /= trans[k].sum()
    lens = [len(v[0]) for v in R.values() if len(v[0]) > 600]
    onsets = [datetime.fromtimestamp(v[0][0]).hour + datetime.fromtimestamp(v[0][0]).minute / 60 for v in R.values()]
    # 심박 모델
    means, offs, res = [], {s: [] for s in ST}, []
    trend = []
    for t, lab, hr in R.values():
        h = np.interp(t, hr.t.values, hr.hr.values)
        m = h.mean()
        means.append(m)
        for s in ST:
            if (lab == s).sum() > 10:
                offs[s].append(h[lab == s].mean() - m)
        fr = np.arange(len(t)) / len(t)
        trend.append(np.polyfit(fr, h - m, 1))
    off = {s: (np.mean(v) if v else 0.0) for s, v in offs.items()}
    hm = []
    for t, lab, hr in R.values():
        hh = hr[(hr.t >= t[0]) & (hr.t <= t[-1])].hr.values
        if len(hh) > 20:
            r = hh - pd.Series(hh).rolling(9, center=True, min_periods=1).mean().values
            hm.append((np.corrcoef(r[:-1], r[1:])[0, 1], r.std()))
    phi, sig = np.nanmean([a for a, _ in hm]), np.mean([b for _, b in hm])
    return dict(dur=dur, trans=trans, lens=lens, onsets=onsets, hr_mean=(np.mean(means), np.std(means)), off=off,
                trend=np.mean(trend, 0), phi=phi, sig=sig)


def gen_stages(M, rng):
    n = int(rng.choice(M["lens"]) * rng.uniform(0.9, 1.1))
    lab, s = [], "Light"
    while len(lab) < n:
        p = min(int(len(lab) / n * 3), 2)
        d = M["dur"][(s, p)] or M["dur"][(s, 1)] or [10]
        lab += [s] * int(rng.choice(d))
        s = ST[rng.choice(4, p=M["trans"][(s, p)])]
    return np.array(lab[:n])


def gen_hr(M, lab, rng):
    n = len(lab)
    k = np.arange(0, n, 3)  # 1.5분 간격(밴드 심박 간격과 비슷)
    base = rng.normal(*M["hr_mean"])
    so = pd.Series([M["off"][s] for s in lab]).rolling(10, center=True, min_periods=1).mean().values[k]
    fr = k / n
    e = np.zeros(len(k))
    for i in range(1, len(k)):
        e[i] = M["phi"] * e[i - 1] + rng.normal(0, M["sig"] * np.sqrt(max(1 - M["phi"] ** 2, 0.05)))
    return k, base + so + np.polyval(M["trend"], fr) + e


def train_cvae(D, seed=0):
    cols = list(V.X(D, N[0], ["B", "P"]).columns)
    full = {s: V.X(D, s, ["B", "P"])[cols].fillna(0.5).values for s in N}
    pca = PCA(ES.NPC, random_state=0).fit(np.vstack([full[s][~np.isnan(D[s]["y"])] for s in N]))
    Z = {s: pca.transform(full[s]) for s in N}
    mu, sd = np.vstack(list(Z.values())).mean(0), np.vstack(list(Z.values())).std(0) + 1e-6
    Xw, lw = zip(*[ES.windows((Z[s] - mu) / sd, D[s]["y"]) for s in N])
    Xw, lw = np.concatenate(Xw), np.concatenate(lw)
    torch.manual_seed(seed)
    x = torch.tensor(Xw.reshape(len(Xw), -1))
    c = torch.eye(3)[torch.tensor(lw)]
    vae = ES.CVAE(x.shape[1])
    opt = torch.optim.Adam(vae.parameters(), 1e-3)
    for _ in range(ES.EPOCHS):
        for idx in torch.randperm(len(x)).split(128):
            xr, zm, lv = vae(x[idx], c[idx])
            loss = ((xr - x[idx]) ** 2).sum(1).mean() - 0.5 * (1 + lv - zm ** 2 - lv.exp()).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return vae, pca, mu, sd, cols


def gen_radar(G, lab, seed):
    vae, pca, mu, sd, cols = G
    torch.manual_seed(seed)
    m3 = {"Light": 0, "Deep": 1, "REM": 2, "Wake": 0}
    out = []
    for i in range(0, len(lab), ES.SEQ):
        w = lab[i:i + ES.SEQ]
        c = np.bincount([m3[s] for s in w], minlength=3).argmax()
        with torch.no_grad():
            g = vae.sample(torch.eye(3)[[c]]).numpy().reshape(-1, ES.NPC) * sd + mu
        out.append(np.clip(pca.inverse_transform(g), 0, 1)[:, cols.index(MOVE)])
    return np.concatenate(out)[:len(lab)]


def draw(axs, title, t0, lab, hk, hv, mv, synth):
    bg, fg, sub = "#1C1C1E", "#FFFFFF", "#8E8E93"
    for a in axs:
        a.set_facecolor(bg)
        for sp in a.spines.values():
            sp.set_color("#3A3A3C")
        a.tick_params(colors=sub, labelsize=9)
    n = len(lab)
    slept = np.isin(lab, ["Deep", "Light", "REM"]).sum() * 0.5
    deep = (lab == "Deep").sum() / max(np.isin(lab, ["Deep", "Light", "REM"]).sum(), 1)
    clock = lambda e: datetime.fromtimestamp(t0 + e * 30).strftime("%H:%M")  # noqa: E731
    tag = "  [합성 - 실제 기록 아님]" if synth else "  [실제 밴드 기록]"
    a = axs[0]
    a.axis("off")
    a.text(0, 0.95, title + tag, color="#FF9F0A" if synth else "#30D158", fontsize=13, weight="bold", va="top")
    a.text(0, 0.55, f"{int(slept // 60)} hrs {int(slept % 60)} mins", color=fg, fontsize=20, weight="bold", va="top")
    a.text(0.55, 0.55, clock(0), color=fg, fontsize=20, weight="bold", va="top")
    a.text(0.82, 0.55, f"{deep:.0%}", color=fg, fontsize=20, weight="bold", va="top")
    a.text(0, 0.12, "Time", color=sub, fontsize=10)
    a.text(0.55, 0.12, "Fell asleep", color=sub, fontsize=10)
    a.text(0.82, 0.12, "Deep sleep", color=sub, fontsize=10)
    # 단계 그래프(밴드 앱 모양)
    a = axs[1]
    for s, d, fr in bouts(lab):
        i = int(round(fr * n))
        lv = LEVEL[s]
        a.add_patch(plt.Rectangle((i, lv), d, 0.8, color=COL[s], lw=0))
    b = bouts(lab)
    for (s1, d1, f1), (s2, _, _) in zip(b, b[1:]):
        x = int(round(f1 * n)) + d1
        lo, hi = sorted([LEVEL[s1], LEVEL[s2]])
        a.add_patch(plt.Rectangle((x - 1.5, lo + 0.4), 3, hi - lo, color=COL[s2], lw=0, alpha=0.9))
    a.set_xlim(0, n)
    a.set_ylim(-0.2, 3.9)
    a.set_yticks([0.4, 1.4, 2.4, 3.4], ["Deep", "Light", "REM", "Awake"])
    ticks = np.linspace(0, n - 1, 5).astype(int)
    a.set_xticks(ticks, [clock(i) for i in ticks])
    for y in (1, 2, 3):
        a.axhline(y - 0.1, color="#3A3A3C", ls="--", lw=0.6)
    if synth:
        a.text(n / 2, 1.9, "SYNTHETIC", color="#FFFFFF", alpha=0.12, fontsize=34, ha="center", va="center", weight="bold")
    # 단계별 시간
    a = axs[2]
    mins = [(lab == s).sum() * 0.5 for s in ["Deep", "Light", "REM", "Wake"]]
    tot = sum(mins[:3])
    a.barh(range(4), mins, color=[COL[s] for s in ["Deep", "Light", "REM", "Wake"]])
    for i, m in enumerate(mins):
        a.text(m + 3, i, f"{int(m // 60)}h {int(m % 60)}m  ({m / max(tot, 1):.0%})", color=fg, va="center", fontsize=9)
    a.set_yticks(range(4), ["Deep", "Light", "REM", "Awake"])
    a.set_xlim(0, max(mins) * 1.6)
    a.invert_yaxis()
    # 심박
    a = axs[3]
    a.plot(hk, hv, color="#FF453A", lw=1.4)
    a.fill_between(hk, 0, hv, color="#FF453A", alpha=0.18)
    a.set_ylim(40, 110)
    a.set_xlim(0, n)
    a.set_xticks(ticks, [clock(i) for i in ticks])
    a.set_ylabel("BPM", color=sub)
    a.grid(axis="y", color="#3A3A3C", lw=0.6)
    a.text(0.01, 0.92, f"{hv.min():.0f}-{hv.max():.0f} BPM · 평균 {hv.mean():.0f}", transform=a.transAxes, color=fg, fontsize=10, va="top")
    # 레이더 움직임
    a = axs[4]
    a.plot(np.arange(len(mv)), pd.Series(mv).rolling(5, center=True, min_periods=1).mean(), color="#BF5AF2", lw=1)
    a.set_xlim(0, n)
    a.set_ylim(0, 1)
    a.set_xticks(ticks, [clock(i) for i in ticks])
    a.set_ylabel("레이더 움직임\n(밤 안 순위)", color=sub, fontsize=9)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    rng = np.random.default_rng(seed)
    R = {s: band_epochs(s) for s in N}
    M = learn(R)
    D = V.load()
    print("CVAE 학습(16밤 레이더 특징)...", flush=True)
    G = train_cvae(D, seed)
    real = "M01_night19"
    t, lab, hr = R[real]
    hk = (hr.t.values - t[0]) / 30
    keep = (hk >= 0) & (hk <= len(t))
    # 실제 레이더 움직임: 캐시 에폭(밴드 시작 기준)과 길이 맞춤
    mv_real = D[real]["B"][MOVE].values[:len(t)]
    cols = [("실제 19일차 (11/14)", t[0], lab, hk[keep], hr.hr.values[keep], mv_real, False)]
    for j, name in enumerate(["합성 밤 A", "합성 밤 B"]):
        sl = gen_stages(M, rng)
        on = rng.choice(M["onsets"])
        t0 = datetime(2026, 11, 20, int(on), int((on % 1) * 60)).timestamp()
        k, h = gen_hr(M, sl, rng)
        mv = gen_radar(G, sl, seed + j)
        cols.append((name, t0, sl, k, h, mv, True))
    fig = plt.figure(figsize=(19, 15), facecolor="#000000")
    gs = fig.add_gridspec(5, 3, height_ratios=[0.9, 2.2, 1.3, 1.8, 1.2], hspace=0.45, wspace=0.18, left=0.05, right=0.98, top=0.93, bottom=0.04)
    for c, args in enumerate(cols):
        draw([fig.add_subplot(gs[r, c]) for r in range(5)], *args)
    fig.suptitle("실제 밤 vs 합성 밤 (단계 흐름: 16밤 밴드 기록 세미마르코프 / 심박: 단계별 심박 모델 / 레이더 움직임: 조건부 VAE)",
                 color="#FFFFFF", fontsize=14, weight="bold")
    fig.savefig(OUT, dpi=90, facecolor="#000000")
    print("저장", OUT)
    print("단계 지속(중앙값, 에폭) Deep/Light/REM:", [int(np.median(sum([M['dur'][(s, p)] for p in range(3)], []))) for s in ["Deep", "Light", "REM"]],
          "| 심박 단계 차이:", {k: round(v, 1) for k, v in M["off"].items()})


if __name__ == "__main__":
    main()
