"""
밤샘 실험 A/B/C: 캐시된 윈도우(sleep_windows_cache)로 5단계 모델을 여러 설정으로 학습하고
논문과 같은 지표(정확도, Cohen's kappa, macro F1)를 5/4/3/2단계 기준으로 비교한다.

  A: 출력 방식 — 마지막 스텝만(기존) vs 미래 문맥 포함(label을 k에폭 앞으로 이동) vs 전 스텝 seq2seq
  B: 밤 단위 정규화(per-night z-score) vs 전체 공통 정규화
  C: 모델 용량/구조 — 2층 BiGRU(h128/h256), TCN+BiGRU

공통: 5단계, 클래스 가중치 power 0.5(앞선 실험으로 확정), 2에폭(앞선 15에폭 실험에서 1~2에폭에 수렴하는 걸 확인함).
한 모델의 5단계 예측을 합쳐서(N1+N2 등) 4/3/2단계 지표도 같이 낸다.

속도: 이전엔 샘플 하나씩 꺼내는 DataLoader가 병목이었을 가능성이 커서, 전체를 텐서로 올려두고
배치 단위로 인덱싱하는 방식으로 바꿨다.

사용법:
  python3 -u scripts/overnight_experiments.py --smoke          # 소규모 동작 확인
  python3 -u scripts/overnight_experiments.py                  # 전체 실행
  python3 -u scripts/overnight_experiments.py --only A0 A1     # 이름이 해당 문자열로 시작하는 것만
"""
import argparse
import json
import os
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

ROOT = os.path.join(os.path.dirname(__file__), "..")
CACHE = os.path.join(ROOT, "data", "processed", "sleep_windows_cache")
OUT = os.path.join(ROOT, "monitor", "overnight")
MODELS = os.path.join(ROOT, "models")
device = torch.device("xpu" if torch.xpu.is_available() else "cpu")

L = 20                 # 윈도우 길이(에폭)
N_FEAT = 12
MINUTES_CH = 11        # minutes_since_start 채널(밤 단위 정규화에서 제외)
WEIGHT_POWER = 0.5
BATCH = 1024

LUT = np.full(10, -1, dtype=np.int64)
for raw, idx in {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}.items():
    LUT[raw] = idx
TO4 = np.array([0, 1, 1, 2, 3])   # Wake, Light(N1+N2), Deep(N3), REM
TO3 = np.array([0, 1, 1, 1, 2])   # Wake, NREM, REM
TO2 = np.array([0, 1, 1, 1, 1])   # Wake, Sleep

BASE = dict(mode="last", k=0, arch="bigru", hidden=64, layers=1, dropout=0.0,
            head_dim=32, epochs=2, per_night=False)
CONFIGS = [
    dict(name="A0_last_k0_h64", mode="last"),
    dict(name="A1_pos_k3_h64", mode="pos", k=3),
    dict(name="A2_pos_k10_h64", mode="pos", k=10),
    dict(name="A3_s2s_h64", mode="s2s"),
    dict(name="B1_s2s_h64_pernight", mode="s2s", per_night=True),
    dict(name="C1_s2s_bigru_h128_l2", mode="s2s", hidden=128, layers=2, dropout=0.2, head_dim=64, max_minutes=90),
    dict(name="C2_s2s_tcnbigru_h128", mode="s2s", arch="tcnbigru", hidden=128, head_dim=64, max_minutes=90),
    dict(name="C3_s2s_bigru_h256_l2", mode="s2s", hidden=256, layers=2, dropout=0.2, head_dim=64, epochs=2, max_minutes=100),
]


# ---------------------------------------------------------------- 모델
class SeqModel(nn.Module):
    def __init__(self, arch, hidden, layers, dropout, head_dim, n_cls=5):
        super().__init__()
        self.arch = arch
        in_dim = N_FEAT
        if arch == "tcnbigru":
            self.convs = nn.ModuleList([nn.Conv1d(N_FEAT, 32, k, padding=k // 2) for k in (3, 5, 9)])
            in_dim = 96
        self.gru = nn.GRU(in_dim, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden * 2, head_dim), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(head_dim, n_cls))

    def forward(self, x):                      # (B, L, F) -> (B, L, C)
        if self.arch == "tcnbigru":
            z = x.transpose(1, 2)
            x = torch.cat([torch.relu(c(z)) for c in self.convs], dim=1).transpose(1, 2)
        out, _ = self.gru(x)
        return self.head(out)


# ---------------------------------------------------------------- 데이터
def load_split(name, limit=None):
    z = np.load(os.path.join(CACHE, f"{name}.npz"))
    X, raw, night = z["X"], z["raw_stage"], z["night_id"]
    if limit:  # 슬라이스는 원본 전체를 붙잡고 있으니 복사해서 원본을 해제
        X, raw, night = X[:limit].copy(), raw[:limit].copy(), night[:limit].copy()
    return np.ascontiguousarray(X), LUT[raw], night


def per_night_norm(X, night):
    """각 밤의 에폭별 피처(윈도우의 마지막 행)로 밤 단위 평균/표준편차를 구해 z-score.
    minutes_since_start 채널은 그대로 둔다. 제자리 연산."""
    _, inv = np.unique(night, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    last = X[:, -1, :]
    for f in range(N_FEAT):
        if f == MINUTES_CH:
            continue
        col = last[:, f].astype(np.float64)
        mean = np.bincount(inv, weights=col) / cnt
        var = np.bincount(inv, weights=col * col) / cnt - mean ** 2
        std = np.sqrt(np.maximum(var, 0.0)) + 1e-6
        m32, s32 = mean.astype(np.float32), std.astype(np.float32)
        for a in range(0, len(X), 500_000):
            b = min(a + 500_000, len(X))
            X[a:b, :, f] = (X[a:b, :, f] - m32[inv[a:b]][:, None]) / s32[inv[a:b]][:, None]


def shifted(y, night, shift):
    """윈도우 i의 라벨을 'i-shift번째 윈도우의 마지막 에폭 라벨'로 이동(같은 밤 안에서만). 없으면 -1."""
    if shift == 0:
        return y.copy()
    out = np.full_like(y, -1)
    out[shift:] = y[:-shift]
    bad = night[shift:] != night[:-shift]
    view = out[shift:]
    view[bad] = -1
    return out


def batch_labels(idx, shifts, y_t, night_t):
    """배치 윈도우 idx들에 대해 각 shift 위치의 라벨 (B, len(shifts)). 밤 경계 넘으면 -1."""
    src = idx[:, None] - shifts[None, :]
    valid = src >= 0
    src_c = src.clamp(min=0)
    valid &= night_t[src_c] == night_t[idx][:, None]
    lab = y_t[src_c].clone()
    lab[~valid] = -1
    return lab


# ---------------------------------------------------------------- 평가
def metrics_from_5(y_true, y_pred):
    out = {}
    for tag, lut in (("5c", None), ("4c", TO4), ("3c", TO3), ("2c", TO2)):
        t = y_true if lut is None else lut[y_true]
        p = y_pred if lut is None else lut[y_pred]
        out[tag] = dict(acc=float(accuracy_score(t, p)), kappa=float(cohen_kappa_score(t, p)),
                        f1=float(f1_score(t, p, average="macro")))
    return out


@torch.no_grad()
def predict_positions(model, X, positions, bs=8192):
    """모델 출력의 지정한 위치들에서 argmax 예측을 반환 {pos: (N,)}."""
    model.eval()
    preds = {p: [] for p in positions}
    Xt = torch.from_numpy(X)
    for i in range(0, len(Xt), bs):
        out = model(Xt[i:i + bs].to(device))
        for p in positions:
            preds[p].append(out[:, p, :].argmax(1).cpu().numpy())
    return {p: np.concatenate(v) for p, v in preds.items()}


# ---------------------------------------------------------------- 학습
def run(cfg, smoke=False):
    cfg = {**BASE, **cfg}
    name = cfg["name"]
    t0 = time.time()
    print(f"\n{'=' * 60}\n[{name}] {json.dumps({k: v for k, v in cfg.items() if k != 'name'})}\n{'=' * 60}", flush=True)

    limit_tr, limit_va = (300_000, 100_000) if smoke else (None, None)
    X, y, night = load_split("train", limit_tr)
    Xv, yv, nightv = load_split("val", limit_va)
    if cfg["per_night"]:
        per_night_norm(X, night)
        per_night_norm(Xv, nightv)
    print(f"  데이터 로드 {time.time() - t0:.0f}초 | train {len(X):,} / val {len(Xv):,}", flush=True)

    mode, k = cfg["mode"], cfg["k"]
    if mode == "last":
        train_pos, eval_ks = [L - 1], [0]
    elif mode == "pos":
        train_pos, eval_ks = [L - 1 - k], [k]
    else:
        train_pos, eval_ks = list(range(L)), [0, 3, 10]
    shifts = torch.tensor([L - 1 - p for p in train_pos], dtype=torch.long)

    Xt = torch.from_numpy(X)
    y_t, night_t = torch.from_numpy(y), torch.from_numpy(night.astype(np.int64))

    counts = np.bincount(y[y >= 0], minlength=5).astype(np.float64)
    w = torch.tensor((len(y) / (5 * np.maximum(counts, 1))) ** WEIGHT_POWER, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=w, ignore_index=-1)

    torch.manual_seed(42)
    model = SeqModel(cfg["arch"], cfg["hidden"], cfg["layers"], cfg["dropout"], cfg["head_dim"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cfg["epochs"])
    pos_t = torch.tensor(train_pos, dtype=torch.long)
    print(f"  파라미터 {n_params:,}개 | 학습 위치 {len(train_pos)}개 | 장치 {device}", flush=True)

    n = len(Xt)
    max_sec = cfg.get("max_minutes", 150) * 60
    for epoch in range(cfg["epochs"]):
        te = time.time()
        model.train()
        perm = torch.randperm(n)
        total, steps = 0.0, 0
        for i in range(0, n - BATCH + 1, BATCH):
            idx = perm[i:i + BATCH]
            xb = Xt[idx].to(device)
            lab = batch_labels(idx, shifts, y_t, night_t).to(device)          # (B, P)
            logits = model(xb)[:, pos_t.to(device), :]                         # (B, P, C)
            loss = criterion(logits.reshape(-1, 5), lab.reshape(-1))
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += loss.item()
            steps += 1
        sched.step()
        print(f"  [epoch {epoch + 1}/{cfg['epochs']}] loss={total / steps:.4f} ({(time.time() - te) / 60:.1f}분)", flush=True)
        if time.time() - t0 > max_sec and epoch + 1 < cfg["epochs"]:
            print(f"  ⚠ 시간 제한({cfg.get('max_minutes', 150)}분) 초과: 남은 에폭 생략하고 평가", flush=True)
            break

    positions = [L - 1 - kk for kk in eval_ks]
    preds = predict_positions(model, Xv, positions)
    result = dict(name=name, cfg={k_: v for k_, v in cfg.items() if k_ != "name"}, params=n_params,
                  minutes=round((time.time() - t0) / 60, 1), eval={})
    for kk in eval_ks:
        yk = shifted(yv, nightv, kk)
        valid = yk >= 0
        m = metrics_from_5(yk[valid], preds[L - 1 - kk][valid])
        result["eval"][f"k{kk}"] = m
        print(f"  [k={kk} 지연 {kk * 30}초] 5c acc {m['5c']['acc']:.3f} κ {m['5c']['kappa']:.3f} | "
              f"4c acc {m['4c']['acc']:.3f} κ {m['4c']['kappa']:.3f} | "
              f"3c acc {m['3c']['acc']:.3f} | 2c acc {m['2c']['acc']:.3f} κ {m['2c']['kappa']:.3f}", flush=True)

    if not smoke:
        torch.save({"state_dict": model.state_dict(), "cfg": cfg, "layout": "L20_F12"},
                   os.path.join(MODELS, f"overnight_{name}.pt"))
    return result


def write_summary(results):
    lines = ["# 밤샘 실험 결과 요약 (5단계 학습 모델, 검증셋 1,551밤)", "",
             "기준(기존 5단계 w=0.5, 15에폭): 4단계 정확도 0.631 / κ 0.461, 5단계 0.601 / κ 0.442", "",
             "| 실험 | 지연 | 파라미터 | 5c acc | 5c κ | 4c acc | 4c κ | 3c acc | 2c acc | 2c κ | 소요(분) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for kk, m in r["eval"].items():
            lat = int(kk[1:]) * 30
            lines.append(f"| {r['name']} | {lat}초 | {r['params']:,} | {m['5c']['acc']:.3f} | {m['5c']['kappa']:.3f} | "
                         f"{m['4c']['acc']:.3f} | {m['4c']['kappa']:.3f} | {m['3c']['acc']:.3f} | "
                         f"{m['2c']['acc']:.3f} | {m['2c']['kappa']:.3f} | {r['minutes']} |")
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def pick_final(results):
    """s2s 계열 중 k=3 기준 4단계 κ가 가장 높은 구조 + (B1이 A3보다 좋으면) 밤 단위 정규화."""
    by_name = {r["name"]: r for r in results}
    s2s = [r for r in results if r["cfg"]["mode"] == "s2s" and "k3" in r["eval"]]
    if not s2s:
        return None
    best = max(s2s, key=lambda r: r["eval"]["k3"]["4c"]["kappa"])
    cfg = dict(best["cfg"])
    if "A3_s2s_h64" in by_name and "B1_s2s_h64_pernight" in by_name:
        a3 = by_name["A3_s2s_h64"]["eval"]["k3"]["4c"]["kappa"]
        b1 = by_name["B1_s2s_h64_pernight"]["eval"]["k3"]["4c"]["kappa"]
        cfg["per_night"] = bool(b1 > a3)
    cfg.update(name=f"FINAL_from_{best['name']}", epochs=4, max_minutes=150)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-final", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    results_path = os.path.join(OUT, "results_smoke.jsonl" if args.smoke else "results.jsonl")
    done = []
    if os.path.exists(results_path) and not args.smoke:
        done = [json.loads(l) for l in open(results_path)]
    done_names = {r["name"] for r in done}

    todo = [c for c in CONFIGS if not args.only or any(c["name"].startswith(o) for o in args.only)]
    results = list(done)
    for cfg in todo:
        if cfg["name"] in done_names:
            print(f"[건너뜀] {cfg['name']} (이미 완료)", flush=True)
            continue
        if args.smoke:
            cfg = {**cfg, "epochs": 1}
        try:
            r = run(cfg, smoke=args.smoke)
        except Exception:
            print(f"[실패] {cfg['name']}\n{traceback.format_exc()}", flush=True)
            continue
        results.append(r)
        with open(results_path, "a") as f:
            f.write(json.dumps(r) + "\n")
        if not args.smoke:
            write_summary(results)

    if not args.smoke and not args.no_final and not args.only:
        fcfg = pick_final(results)
        if fcfg and fcfg["name"] not in {r["name"] for r in results}:
            print(f"\n[최종 후보 선택] {fcfg['name']} per_night={fcfg['per_night']}", flush=True)
            try:
                r = run(fcfg)
                results.append(r)
                with open(results_path, "a") as f:
                    f.write(json.dumps(r) + "\n")
                write_summary(results)
            except Exception:
                print(f"[실패] FINAL\n{traceback.format_exc()}", flush=True)
    print("\n전체 완료", flush=True)


if __name__ == "__main__":
    main()
