"""
합성 데이터 실험(조건부 VAE; TSGM 0.1.0 cBetaVAE는 torch 백엔드에서 형상 버그로 동작 안 해 같은 개념을 PyTorch로 직접 구현). 학습 밤의 에폭 특징(B+P)으로 단계별 10분(20에폭) 창을 생성하는 cBetaVAE를 학습하고,
생성한 창을 실제 학습 데이터에 더해 3단계 모델을 학습한다. 평가는 16밤 한 밤 빼기(평가 밤은 생성 모델 학습에도 안 씀).
  - 특징 차원이 커서(약 250) 학습 밤으로 맞춘 PCA 24차원 공간에서 생성 후 원래 특징으로 되돌림(0~1로 자름)
  - 창 라벨: 창 안 75% 이상이 같은 단계인 창만 사용(순수 창), 생성 수는 실제 학습 에폭 수 x RATIO, 단계 비율은 실제와 같게
  - 비교: v1(로지스틱, Deep C=1e-4 / REM C=1e-2), gbm_reg(B+P 부스팅, 강한 규제) 각각 합성 없음 / 합성 0.5배 / 1배
실행: python3 scripts/eval_synth_tsgm.py
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import eval_radar_wifi_fusion as FU  # noqa: E402
import stage_calib_v4 as V  # noqa: E402


class CVAE(nn.Module):
    """단계 라벨 조건부 VAE(창 전체를 펼쳐 MLP로 인코딩/디코딩). TSGM cBetaVAE와 같은 구조 개념."""

    def __init__(self, d, z=16, h=256):
        super().__init__()
        self.z = z
        self.enc = nn.Sequential(nn.Linear(d + 3, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2 * z))
        self.dec = nn.Sequential(nn.Linear(z + 3, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, x, c):
        mu, lv = self.enc(torch.cat([x, c], 1)).chunk(2, 1)
        zz = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        return self.dec(torch.cat([zz, c], 1)), mu, lv

    def sample(self, c):
        return self.dec(torch.cat([torch.randn(len(c), self.z), c], 1))


SEQ, STRIDE, LATENT, NPC, EPOCHS = 20, 4, 8, 24, 40
RATIOS = (0.0, 0.5, 1.0)


def windows(F, y):
    Xs, ls = [], []
    for i in range(0, len(y) - SEQ + 1, STRIDE):
        w = y[i:i + SEQ]
        if np.isnan(w).any():
            continue
        c = np.bincount(w.astype(int), minlength=3)
        if c.max() >= 0.75 * SEQ:
            Xs.append(F[i:i + SEQ])
            ls.append(int(c.argmax()))
    return np.array(Xs, dtype="float32"), np.array(ls)


def synth(D, tr, cols, n_total, seed):
    full = {s: V.X(D, s, ["B", "P"])[cols].values for s in tr}
    pca = PCA(NPC, random_state=0).fit(np.vstack([full[s][~np.isnan(D[s]["y"])] for s in tr]))
    Z = {s: pca.transform(full[s]) for s in tr}
    mu, sd = np.vstack(list(Z.values())).mean(0), np.vstack(list(Z.values())).std(0) + 1e-6
    Xw, lw = zip(*[windows((Z[s] - mu) / sd, D[s]["y"]) for s in tr])
    Xw, lw = np.concatenate(Xw), np.concatenate(lw)
    torch.manual_seed(seed)
    x = torch.tensor(Xw.reshape(len(Xw), -1))
    c = torch.eye(3)[torch.tensor(lw)]
    vae = CVAE(x.shape[1])
    opt = torch.optim.Adam(vae.parameters(), 1e-3)
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(x)).split(128):
            xr, zm, lv = vae(x[idx], c[idx])
            loss = ((xr - x[idx]) ** 2).sum(1).mean() - 0.5 * (1 + lv - zm ** 2 - lv.exp()).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    prop = np.bincount(np.concatenate([D[s]["y"][~np.isnan(D[s]["y"])] for s in tr]).astype(int), minlength=3)
    prop = prop / prop.sum()
    n_win = int(n_total / SEQ)
    lab = np.random.default_rng(seed).choice(3, n_win, p=prop)
    with torch.no_grad():
        g = vae.sample(torch.eye(3)[torch.tensor(lab)]).numpy().reshape(-1, NPC) * sd + mu
    Xs = np.clip(pca.inverse_transform(g), 0, 1)
    return pd.DataFrame(Xs, columns=cols), np.repeat(lab, SEQ)


def fit_pred(kind, Xd, yd, te_X, prem_cols):
    mk = (lambda c: LogisticRegression(C=c, max_iter=5000)) if kind == "v1" else \
        (lambda c: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03, max_depth=3, min_samples_leaf=300,
                                                  l2_regularization=5.0, random_state=0))
    md = mk(1e-4).fit(Xd, yd == 1)
    nd = yd != 1
    rc = prem_cols if kind == "v1" else Xd.columns
    mr = mk(1e-2).fit(Xd.loc[nd, rc], yd[nd] == 2)
    return md.predict_proba(te_X)[:, 1], V.smooth(mr.predict_proba(te_X[rc])[:, 1], 20)


def main():
    D = V.load()
    N = V.NIGHTS
    cols = list(V.X(D, N[0], ["B", "P"]).columns)
    pcols = list(D[N[0]]["P"].columns)
    res = {(k, r): ([], []) for k in ("v1", "gbm_reg") for r in RATIOS}
    for i, te in enumerate(N):
        tr = [s for s in N if s != te]
        ok = {s: ~np.isnan(D[s]["y"]) for s in tr}
        Xr = pd.concat([V.X(D, s, ["B", "P"])[cols][ok[s]] for s in tr], ignore_index=True)
        yr = np.concatenate([D[s]["y"][ok[s]] for s in tr]).astype(int)
        Xs, ys = synth(D, tr, cols, int(len(yr) * max(RATIOS)), seed=i)
        te_X = V.X(D, te, ["B", "P"])[cols]
        y = D[te]["y"]
        m = ~np.isnan(y)
        line = f"{te:<12}"
        for r in RATIOS:
            k_n = int(len(yr) * r)
            Xd = pd.concat([Xr, Xs.iloc[:k_n]], ignore_index=True)
            yd = np.concatenate([yr, ys[:k_n]])
            for kind in ("v1", "gbm_reg"):
                pdp, prem = fit_pred(kind, Xd, yd, te_X, pcols)
                p = FU.assign(FU.rank(pdp), FU.rank(prem))
                res[(kind, r)][0].append(y[m].astype(int))
                res[(kind, r)][1].append(p[m])
                line += f" | {kind} x{r} {cohen_kappa_score(y[m].astype(int), p[m]):+.3f}"
        print(line, flush=True)
    print()
    for (kind, r), (ys_, ps_) in res.items():
        a, b = np.concatenate(ys_), np.concatenate(ps_)
        per = [cohen_kappa_score(u, v) for u, v in zip(ys_, ps_)]
        print(f"{kind:<8} 합성 x{r}: 합산 κ {cohen_kappa_score(a, b):+.3f} 밤평균 {np.mean(per):+.3f} (최저 {min(per):+.3f}) "
              f"정확도 {accuracy_score(a, b):.3f} Deep F1 {f1_score(a == 1, b == 1):.2f} REM F1 {f1_score(a == 2, b == 2):.2f}")


if __name__ == "__main__":
    main()
