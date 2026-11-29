"""
wav2sleep 우리 밤 적응(16밤 한 밤 빼기, 평가 밤은 학습에 안 씀). 입력: 레이더 호흡 파형(THX).
  emb_lr   사전학습 모델의 에폭 임베딩(시퀀스 믹서 출력 128차원)을 특징으로 Deep/REM 로지스틱 -> 고정 비율
  ft       시퀀스 믹서 + 분류기만 미세조정(신호 인코더·에폭 믹서는 고정), 라벨 L/D/R(Wake 없음)
  ft+best  ft 점수와 기존 최고(coral lr+watch) 순위 평균
실행: ~/venvs/w2s/bin/python scripts/w2s_finetune.py
"""
import copy
import os
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import eval_radar_wifi_fusion as FU  # noqa: E402
import predict_stage_from_sensor as P  # noqa: E402
import rem_phase_features as R  # noqa: E402
import stage_calib_v4 as V  # noqa: E402
import w2s_infer as WI  # noqa: E402
from wav2sleep import load_model  # noqa: E402
from wav2sleep.data.dataset import ParquetDataset  # noqa: E402

N = V.NIGHTS
CACHE = os.path.join(V.ROOT, "data", "processed", "w2s_mixed.pkl")
BEST = pickle.load(open(os.path.join(V.ROOT, "data", "processed", "best_coral_scores.pkl"), "rb"))
torch.set_num_threads(os.cpu_count())


def mixed_features(model):
    """에폭 믹서 출력(고정) [S,128]과 라벨."""
    if os.path.exists(CACHE):
        return pickle.load(open(CACHE, "rb"))
    ph = R.load_phase()
    t = ph.t_pc.values
    out = {}
    for s in N:
        ep, _ = P.table_from_mm(s, None, None)
        n = len(ep)
        t0 = ep.t.values[0]
        m = (t >= t0 - 60) & (t <= t0 + n * 30 + 60)
        x = torch.tensor(WI.resample(t[m], ph["breath_phase"].values[m], t0, n, 256), dtype=torch.float32)
        sig = ParquetDataset._zscore_normalize({"THX": x})
        for col in ("ECG", "PPG", "ABD"):
            sig[col] = torch.full((n * WI.SPE[col],), float("-inf"))
        with torch.inference_mode():
            z = model.epoch_mixer(model.signal_encoders({k: v[None] for k, v in sig.items()}))
        out[s] = {"z": z[0].clone(), "y": ep.stage.map({"Light": 0, "Deep": 1, "REM": 2}).values}
        print("임베딩", s, tuple(z.shape), flush=True)
    pickle.dump(out, open(CACHE, "wb"))
    return out


def head_forward(seq, clf, z):
    return clf(seq(z[None]))[0]


def finetune(model, Z, tr, steps=300, lr=1e-4, seed=0):
    torch.manual_seed(seed)
    seq = copy.deepcopy(model.sequence_mixer).train()
    clf = copy.deepcopy(model.classifier).train()
    opt = torch.optim.AdamW(list(seq.parameters()) + list(clf.parameters()), lr=lr, weight_decay=1e-2)
    # 우리 라벨 0/1/2(L/D/R) -> 모델 클래스 1/2/3, Wake(0)는 학습 대상 아님
    w = torch.tensor([0.0, 1.0, 1.0, 1.0])
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        s = tr[rng.integers(len(tr))]
        z, y = Z[s]["z"], Z[s]["y"]
        n = len(y)
        L = min(n, 480)  # 4시간 무작위 구간
        a = rng.integers(0, n - L + 1)
        yy = torch.tensor(np.nan_to_num(y[a:a + L], nan=-2).astype(int) + 1)
        logits = head_forward(seq, clf, z[a:a + L])
        loss = torch.nn.functional.cross_entropy(logits, yy.clamp(min=0), weight=w, reduction="none")
        loss = (loss * (yy >= 1)).sum() / (yy >= 1).sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    seq.eval()
    clf.eval()
    return seq, clf


def scores_from_probs(p):
    return FU.rank(p[:, 2]), FU.rank(V.smooth(p[:, 3] / (p[:, 1] + p[:, 3] + 1e-9), 5))


def main():
    model = load_model("hf://joncarter/wav2sleep", device="cpu")
    Z = mixed_features(model)
    with torch.inference_mode():
        E = {s: model.sequence_mixer(Z[s]["z"][None])[0].numpy() for s in N}
    cfgs = [("ft", 300, 1e-4), ("ft_long", 900, 1e-4), ("ft_lo", 600, 3e-5)]
    names = ["zero", "emb_lr"] + [c[0] for c in cfgs] + [c[0] + "+best" for c in cfgs] + ["zero+best"]
    res = {k: ([], []) for k in names}
    for te in N:
        tr = [s for s in N if s != te]
        y = Z[te]["y"]
        m = ~np.isnan(y)
        sc = {}
        with torch.inference_mode():
            p0 = torch.softmax(model.classifier(model.sequence_mixer(Z[te]["z"][None]))[0], -1).numpy()
        sc["zero"] = scores_from_probs(p0)
        ok = {s: ~np.isnan(Z[s]["y"]) for s in tr}
        nd = {s: ok[s] & (Z[s]["y"] != 1) for s in tr}
        rk = lambda A: np.column_stack([FU.rank(A[:, j]) for j in range(A.shape[1])])  # noqa: E731
        Er = {s: rk(E[s]) for s in N}
        md = LogisticRegression(C=1e-3, max_iter=5000).fit(np.vstack([Er[s][ok[s]] for s in tr]), np.concatenate([Z[s]["y"][ok[s]] == 1 for s in tr]))
        mr = LogisticRegression(C=1e-3, max_iter=5000).fit(np.vstack([Er[s][nd[s]] for s in tr]), np.concatenate([Z[s]["y"][nd[s]] == 2 for s in tr]))
        sc["emb_lr"] = (FU.rank(md.predict_proba(Er[te])[:, 1]), FU.rank(V.smooth(mr.predict_proba(Er[te])[:, 1], 20)))
        for name, steps, lr in cfgs:
            seq, clf = finetune(model, Z, tr, steps, lr)
            with torch.inference_mode():
                p = torch.softmax(head_forward(seq, clf, Z[te]["z"]), -1).numpy()
            sc[name] = scores_from_probs(p)
            sc[name + "+best"] = ((sc[name][0] + BEST[te][0]) / 2, (sc[name][1] + BEST[te][1]) / 2)
        sc["zero+best"] = ((sc["zero"][0] + BEST[te][0]) / 2, (sc["zero"][1] + BEST[te][1]) / 2)
        line = f"{te:<12}"
        for k in names:
            p = FU.assign(*sc[k])
            res[k][0].append(y[m].astype(int))
            res[k][1].append(p[m])
            line += f" {k} {cohen_kappa_score(y[m].astype(int), p[m]):+.2f}"
        print(line, flush=True)
    print()
    for k in names:
        ys, ps = res[k]
        a, b = np.concatenate(ys), np.concatenate(ps)
        per = [cohen_kappa_score(u, w) for u, w in zip(ys, ps)]
        print(f"{k:<14} 합산 κ {cohen_kappa_score(a, b):+.3f} 밤평균 {np.mean(per):+.3f} (최저 {min(per):+.3f}) 정확도 {accuracy_score(a, b):.3f} "
              f"Deep F1 {f1_score(a == 1, b == 1):.2f} REM F1 {f1_score(a == 2, b == 2):.2f}", flush=True)


if __name__ == "__main__":
    main()
