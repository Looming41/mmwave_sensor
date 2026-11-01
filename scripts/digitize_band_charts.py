"""
Mi Fitness 앱 화면 캡처에서 그래프를 숫자로 읽는다 (앱이 분/30초 단위 수치를 내보내지 않기 때문).
  - 수면 단계 그래프(IMG: Sleep): 열마다 맨 위 색칠 높이로 Wake/REM/Light/Deep 판정 (1픽셀 ≈ 31.5초)
  - 심박 그래프(IMG: Heart rate): 열마다 적색 영역 맨 위 높이를 BPM으로 환산 (1픽셀 ≈ 1.5분)
검증: 수면 단계별 합계 시간을 앱이 적어 둔 값(Wake 4분, REM 2:17, Light 3:23, Deep 2:55)과 비교하고,
      심박은 건강 앱이 준 시간당 값과 비교한다(시간당 값은 그 시간 최저치에 가까움).
한계: 픽셀 분해능, 시작/끝 시각은 앱 표기(04:17, 12:56) 가정, 심박 y축은 격자선(0~100)으로 보정.
사용법: python3 scripts/digitize_band_charts.py --hr IMG_7691.PNG --sleep IMG_7692.PNG --date 2026-10-24 --out data/own/M01_night1/ref
"""
import argparse
import datetime as dt
import os

import numpy as np
import pandas as pd
from PIL import Image

TZ = dt.timezone(dt.timedelta(hours=9))


def sleep_stages(path, date, t_start="04:17", t_end="12:56", box=(85, 1180, 1090, 1720)):
    """각 단계는 자기 높이 띠(Wake/REM/Light/Deep)로 따로 그려져 있고 전환 열에서는 두 띠가 함께 보인다.
    열마다 색 픽셀 수가 가장 많은 단계를 고르되, 직전 단계가 최대의 70% 이상이면 유지(히스테리시스)한다.
    이 방식이 앱이 적어 둔 단계별 합계 시간과 가장 잘 맞았다(최대 픽셀만 쓰면 REM +26분, Deep -26분 오차)."""
    a = np.array(Image.open(path).convert("RGB")).astype(int)
    x0, y0, x1, y1 = box  # 원본 픽셀: 그래프 상자(범례 제외)
    sub = a[y0:y1, x0:x1]
    r, g, b = sub[..., 0], sub[..., 1], sub[..., 2]
    masks = {
        "Wake": (r > 200) & (g < 170) & (b < 110),
        "REM": (abs(r - 96) < 24) & (abs(g - 192) < 24) & (b > 230),
        "Light": (abs(r - 56) < 24) & (abs(g - 128) < 24) & (b > 215),
        "Deep": (abs(r - 32) < 16) & (abs(g - 40) < 16) & (abs(b - 176) < 28),
    }
    names = list(masks)
    cnt = np.stack([masks[n].sum(0) for n in names], 1)
    cols = np.where(cnt.sum(1) > 0)[0]
    cnt = cnt[cols.min():cols.max() + 1]
    stage, prev = [], None
    for c in cnt:
        mx = c.max()
        if mx == 0:
            stage.append(prev or "Light")
            continue
        cand = [names[i] for i in range(4) if c[i] >= 0.7 * mx]
        prev = prev if prev in cand else names[int(c.argmax())]
        stage.append(prev)
    stage = np.array(stage)
    t0 = dt.datetime.fromisoformat(f"{date} {t_start}").replace(tzinfo=TZ)
    t1 = dt.datetime.fromisoformat(f"{date} {t_end}").replace(tzinfo=TZ)
    t = [t0 + (t1 - t0) * i / (len(stage) - 1) for i in range(len(stage))]
    return pd.DataFrame({"t": [x.timestamp() for x in t], "stage": stage}), (t1 - t0).total_seconds() / len(stage)


def hr_curve(path, date, x_left=72, x_right=1016, y0=729, y100=1364, ymax=100):
    """x_left=00:00, x_right=24:00 (격자 박스), y: 100BPM=y0, 0BPM=y100 (원본 픽셀)."""
    a = np.array(Image.open(path).convert("RGB")).astype(int)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    red = (R > 90) & (R > 2 * G) & (R > 2 * B)
    red[:700, :] = False
    red[1400:, :] = False
    xs = np.where(red.any(0))[0]
    rows = []
    day0 = dt.datetime.fromisoformat(f"{date} 00:00").replace(tzinfo=TZ).timestamp()
    for x in range(xs.min(), xs.max() + 1):
        ys = np.where(red[:, x])[0]
        if not len(ys):
            continue
        bpm = (y100 - ys.min()) / (y100 - y0) * ymax
        rows.append((day0 + (x - x_left) / (x_right - x_left) * 86400, bpm))
    return pd.DataFrame(rows, columns=["t", "hr"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hr"); ap.add_argument("--sleep"); ap.add_argument("--date", required=True)
    ap.add_argument("--hr-ymax", type=float, default=100, help="심박 그래프 세로축 맨 위 값(최대 심박이 높으면 120 등으로 바뀜)")
    ap.add_argument("--sleep-box", default="85,1180,1090,1720", help="수면 그래프 상자 x0,y0,x1,y1 (원본 픽셀)")
    ap.add_argument("--sleep-start", default="04:17", help="앱 수면 그래프 왼쪽 시각(Fell asleep)")
    ap.add_argument("--sleep-end", default="12:56", help="앱 수면 그래프 오른쪽 시각(Woke up)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.sleep:
        df, step = sleep_stages(a.sleep, a.date, a.sleep_start, a.sleep_end, tuple(int(v) for v in a.sleep_box.split(',')))
        df.to_csv(os.path.join(a.out, "band_stage_digitized.csv"), index=False)
        mins = df.stage.value_counts() * step / 60
        print(f"수면 단계 {len(df)}열, 열당 {step:.1f}초")
        print("디지털화한 시간(분):", mins.round(0).astype(int).to_dict(), "(앱이 적어 둔 단계별 시간과 직접 비교할 것)")
    if a.hr:
        df = hr_curve(a.hr, a.date, ymax=a.hr_ymax)
        df.to_csv(os.path.join(a.out, "band_hr_digitized.csv"), index=False)
        print(f"심박 {len(df)}열, 범위 {df.hr.min():.0f}~{df.hr.max():.0f} BPM, 평균 {df.hr.mean():.1f} (앱 요약의 범위/평균과 비교할 것)")
