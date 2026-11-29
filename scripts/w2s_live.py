"""
실시간용 wav2sleep 확률 계산(대시보드 live_stage가 하위 프로세스로 호출, w2s 가상환경 파이썬으로 실행).
입력: 에폭 시작 시각 t0, 에폭 수 n. 레이더 10Hz 호흡 파형(phase_log.csv)을 THX로 넣어 [n,4] 확률(Wake, Light, Deep, REM)을 .npy로 저장.
models/w2s_head_v1.pt 가 있으면 우리 밤으로 미세조정한 시퀀스 믹서+분류기를 사용.
사용법: ~/venvs/w2s/bin/python scripts/w2s_live.py <t0> <n> <out.npy> [호흡파형.npy]
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import rem_phase_features as R  # noqa: E402
import w2s_infer as WI  # noqa: E402
from wav2sleep import load_model  # noqa: E402
from wav2sleep.data.dataset import ParquetDataset  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
HEAD = os.path.join(ROOT, "models", "w2s_head_v1.pt")


def main():
    t0, n, out = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    torch.set_num_threads(2)
    model = load_model("hf://joncarter/wav2sleep", device="cpu")
    if os.path.exists(HEAD):
        st = torch.load(HEAD, weights_only=True)
        model.sequence_mixer.load_state_dict(st["sequence_mixer"])
        model.classifier.load_state_dict(st["classifier"])
    if len(sys.argv) > 4:  # live_stage가 이미 읽은 호흡 파형(npy: [2, m] = t, breath)
        tb = np.load(sys.argv[4])
        tt, bb = tb[0], tb[1]
    else:
        ph = pd.read_csv(R.PHASE, on_bad_lines="skip")
        for c in ph.columns:
            ph[c] = pd.to_numeric(ph[c], errors="coerce")
        ph = ph.dropna().sort_values("t_pc")
        tt, bb = ph.t_pc.values, ph.breath_phase.values
    k = (tt >= t0 - 60) & (tt <= t0 + n * 30 + 60)
    x = torch.tensor(WI.resample(tt[k], bb[k], t0, n, 256), dtype=torch.float32)
    sig = ParquetDataset._zscore_normalize({"THX": x})
    for col in ("ECG", "PPG", "ABD"):
        sig[col] = torch.full((n * WI.SPE[col],), float("-inf"))
    with torch.inference_mode():
        p = torch.softmax(model({k: v[None] for k, v in sig.items()})[0], -1).numpy()[:n]
    np.save(out, p)


if __name__ == "__main__":
    main()
