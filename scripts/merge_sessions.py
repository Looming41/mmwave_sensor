"""
전원 끊김 후 자동 재개로 나뉜 세션(M01_night5, M01_night5_r1, ...)을 하나로 합친다. 원본은 <세션>/parts/ 에 보관한다.
사용법: python3 scripts/merge_sessions.py M01_night5   (M01_night5_r* 를 자동으로 찾아 합침)
"""
import glob
import os
import shutil
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "own")
base = sys.argv[1]
parts = sorted(glob.glob(os.path.join(ROOT, base + "_r*")))
if not parts:
    raise SystemExit("합칠 재개 세션이 없음")
main = os.path.join(ROOT, base)
os.makedirs(os.path.join(main, "parts"), exist_ok=True)
shutil.copy(os.path.join(main, "mmwave.csv"), os.path.join(main, "parts", "mmwave_part0.csv"))
out = [open(os.path.join(main, "mmwave.csv"), "rb").read().rstrip(b"\x00")]  # 전원 끊김으로 생긴 끝의 NUL 제거
for i, p in enumerate(parts, 1):
    b = open(os.path.join(p, "mmwave.csv"), "rb").read().rstrip(b"\x00")
    shutil.copy(os.path.join(p, "mmwave.csv"), os.path.join(main, "parts", f"mmwave_part{i}.csv"))
    out.append(b.split(b"\n", 1)[1] if b"\n" in b else b"")  # 머리글 제거
with open(os.path.join(main, "mmwave.csv"), "wb") as f:
    f.write(b"\n".join(x.strip(b"\n") for x in out) + b"\n")
print(f"{base} + {len(parts)}개 구간 합침 -> {os.path.join(main, 'mmwave.csv')} (원본 구간은 parts/에 보관)")
