"""
wav2sleep(옥스퍼드, MIT, 병원 수면검사 1만+밤 사전학습) 추론: 레이더 10Hz 호흡 파형(breath_phase)을 흉부 호흡(THX)으로,
심박 파형(heart_phase)을 PPG 자리에 넣어 에폭별 4단계 확률(Wake, Light, Deep, REM)을 뽑는다. 우리 밤으로 학습 안 함.
실행: ~/venvs/w2s/bin/python scripts/w2s_infer.py   ->  data/processed/w2s_probs.pkl
"""
import os
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import predict_stage_from_sensor as P  # noqa: E402
import rem_phase_features as R  # noqa: E402
import stage_calib_v4 as V  # noqa: E402
from wav2sleep import load_model  # noqa: E402
from wav2sleep.data.dataset import ParquetDataset  # noqa: E402

OUT = os.path.join(V.ROOT, "data", "processed", "w2s_probs.pkl")
SPE = {"THX": 256, "ABD": 256, "PPG": 1024, "ECG": 1024}
VARIANTS = {"thx": {"THX": "breath_phase"}, "thx_abd": {"THX": "breath_phase", "ABD": "breath_phase"},
            "thx_ppg": {"THX": "breath_phase", "PPG": "heart_phase"}, "ppg": {"PPG": "heart_phase"}}


def resample(t, x, t0, n_ep, spe):
    tt = t0 + (np.arange(n_ep * spe) + 0.5) * 30 / spe
    y = np.interp(tt, t, x, left=0.0, right=0.0)
    gap = np.interp(tt, t[1:], np.diff(t), left=99, right=99) > 2  # 2초 넘는 끊김은 0
    y[gap] = 0.0
    return y


def main():
    model = load_model("hf://joncarter/wav2sleep", device="cpu")
    causal = model.signal_encoders.causal
    print("모델 로드, causal =", causal, flush=True)
    ph = R.load_phase()
    t = ph.t_pc.values
    out = {}
    for s in V.NIGHTS:
        ep, _ = P.table_from_mm(s, None, None)
        n = len(ep)
        t0 = ep.t.values[0]
        m = (t >= t0 - 60) & (t <= t0 + n * 30 + 60)
        out[s] = {}
        for vname, spec in VARIANTS.items():
            sig = {}
            for col, src in spec.items():
                x = resample(t[m], ph[src].values[m], t0, n, SPE[col])
                x = torch.tensor(x, dtype=torch.float32)
                sig[col] = x
            if causal:
                dummy = ParquetDataset.__new__(ParquetDataset)
                dummy.__dict__.update(causal=True)
                sig = ParquetDataset._causal_normalize(dummy, sig)
            else:
                sig = ParquetDataset._zscore_normalize(sig)
            for col in ("ECG", "PPG", "ABD", "THX"):
                if col not in sig:
                    sig[col] = torch.full((n * SPE[col],), float("-inf"))
            with torch.inference_mode():
                logits = model({k: v[None] for k, v in sig.items()})[0]
            out[s][vname] = torch.softmax(logits, -1).numpy()[:n]
        print(s, n, "에폭 | 예측 비율(W/L/D/R) thx", np.round(np.bincount(out[s]["thx"].argmax(1), minlength=4) / n, 2), flush=True)
    pickle.dump(out, open(OUT, "wb"))


if __name__ == "__main__":
    main()
