"""
애플 건강 내보내기(export.xml) 요약 (표준 라이브러리만 사용, 개인 식별 정보는 출력하지 않음).
  - 기록 종류별 개수, 출처(기기/앱)별 개수, 심박·수면 기록 기간
  - 지정한 시간 구간의 심박 샘플 수와 수면 기록(값, 출처, 시작/끝)
사용법: python3 -I scripts/inspect_health_export.py <export.xml> [--from "2026-10-24 01:00" --to "2026-10-24 12:00"]
"""
import argparse
import collections
import xml.etree.ElementTree as ET

ap = argparse.ArgumentParser()
ap.add_argument("xml")
ap.add_argument("--from", dest="t0", default=None)
ap.add_argument("--to", dest="t1", default=None)
a = ap.parse_args()

types = collections.Counter()
sources = collections.defaultdict(collections.Counter)
span = {}
hr_in, sleep_in = [], []
for _, el in ET.iterparse(a.xml, events=("end",)):
    if el.tag != "Record":
        el.clear() if el.tag not in ("HealthData",) else None
        continue
    t, src, st, en = el.get("type"), el.get("sourceName"), el.get("startDate"), el.get("endDate")
    types[t] += 1
    sources[t][src] += 1
    lo, hi = span.get(t, (st, en))
    span[t] = (min(lo, st), max(hi, en))
    if a.t0 and a.t1 and st[:16] >= a.t0 and st[:16] <= a.t1:
        if t == "HKQuantityTypeIdentifierHeartRate":
            hr_in.append((st, src, el.get("value")))
        if t == "HKCategoryTypeIdentifierSleepAnalysis":
            sleep_in.append((st, en, src, el.get("value")))
    el.clear()

print("== 기록 종류 상위 15 ==")
for t, n in types.most_common(15):
    print(f"{n:8d}  {t.replace('HKQuantityTypeIdentifier','').replace('HKCategoryTypeIdentifier','')}")
for t in ("HKQuantityTypeIdentifierHeartRate", "HKCategoryTypeIdentifierSleepAnalysis"):
    print(f"\n== {t} ==")
    print("출처:", dict(sources[t]))
    print("기간:", span.get(t))
if a.t0:
    print(f"\n== {a.t0} ~ {a.t1} 구간 ==")
    print("심박 샘플:", len(hr_in), "| 출처:", dict(collections.Counter(s for _, s, _ in hr_in)))
    for r in sorted(hr_in)[:3] + sorted(hr_in)[-3:]:
        print("  HR", r)
    print("수면 기록:", len(sleep_in))
    for r in sorted(sleep_in):
        print("  SLEEP", r)
