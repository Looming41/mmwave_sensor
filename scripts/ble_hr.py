"""
BLE 표준 심박 프로필(서비스 0x180D, 측정 특성 0x2A37)로 밴드의 실시간 심박을 받는다.
밴드 쪽: 앱 목록 -> 설정 -> Share HR -> 켜기 (스마트밴드 10 공식 안내). 켜져 있어야 컴퓨터에서 보인다.

사용법:
  python3 scripts/ble_hr.py scan [--seconds 15]            # 주변 BLE 기기 목록 (심박 서비스 광고 기기 표시)
  python3 scripts/ble_hr.py listen --address AA:BB:..  [--seconds 60] [--out data/own/<세션>/band_hr.csv]
"""
import argparse
import asyncio
import csv
import os
import time

from bleak import BleakClient, BleakScanner

HR_SERVICE = "0000180d-0000-1000-8000-00805f9b34fb"
HR_MEASUREMENT = "00002a37-0000-1000-8000-00805f9b34fb"


def parse_hr(data: bytearray):
    """BLE Heart Rate Measurement: 첫 바이트 flags 비트0=0이면 uint8, 1이면 uint16."""
    return int.from_bytes(data[1:3], "little") if data[0] & 0x01 else data[1]


async def scan(seconds):
    found = await BleakScanner.discover(timeout=seconds, return_adv=True)
    rows = sorted(found.values(), key=lambda x: -x[1].rssi)
    print(f"{len(rows)}개 기기 발견\n")
    for dev, adv in rows:
        hr = "  <-- 심박 서비스!" if HR_SERVICE in [u.lower() for u in adv.service_uuids] else ""
        name = adv.local_name or dev.name or "(이름 없음)"
        print(f"{dev.address}  RSSI {adv.rssi:4d}  {name}{hr}")


async def listen(address, seconds, out):
    f = open(out, "w", newline="") if out else None
    wr = csv.writer(f) if f else None
    if wr:
        wr.writerow(["t_pc", "hr"])
    n = 0

    def cb(_, data):
        nonlocal n
        hr, t = parse_hr(data), time.time()
        n += 1
        print(f"{time.strftime('%H:%M:%S')}  심박 {hr}", flush=True)
        if wr:
            wr.writerow([f"{t:.3f}", hr]); f.flush()

    async with BleakClient(address, timeout=20) as c:
        await c.start_notify(HR_MEASUREMENT, cb)
        await asyncio.sleep(seconds)
        await c.stop_notify(HR_MEASUREMENT)
    print(f"수신 {n}개")
    if f:
        f.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scan", "listen"])
    ap.add_argument("--address")
    ap.add_argument("--seconds", type=int, default=15)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.mode == "scan":
        asyncio.run(scan(a.seconds))
    else:
        if not a.address:
            raise SystemExit("--address 필요")
        asyncio.run(listen(a.address, a.seconds, a.out))
