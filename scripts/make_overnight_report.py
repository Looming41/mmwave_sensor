"""
밤샘 실험(A/B/C) 결과를 읽어서 보고서(REPORT.md)를 만든다.
  - 기준 대비 개선폭, 실험별 효과 분리(A: 출력방식, B: 정규화, C: 구조/용량), 최고 구성
  - 계층적 분류(train_sleep_hierarchical) 최종 수치도 로그에서 함께 요약

사용법: python3 scripts/make_overnight_report.py [--input monitor/overnight/results.jsonl]
"""
import argparse
import json
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "monitor", "overnight")

# 기존 5단계 모델(w=0.5, 15에폭)을 5/4/3/2단계로 환산한 기준값 (정확도, κ)
BASE = {"5c": (0.601, 0.442), "4c": (0.631, 0.461)}
LIT = "논문(4단계, 심박·호흡, PSG 유래 신호): Sridhar 2020 κ0.66 / TCN-BiGRU-SE κ0.70~0.74"


def fmt(m):
    return f"{m['acc']:.3f} / {m['kappa']:.3f}"


def hier_summary():
    p = os.path.join(ROOT, "monitor", "hierarchical.log")
    if not os.path.exists(p):
        return ["(계층적 분류 로그 없음)"]
    text = open(p).read()
    found = re.findall(r"=== (\w+) 파이프라인 전체 정확도 ===\s*정확도: ([\d.]+) \| macro F1: ([\d.]+)", text)
    if not found:
        return ["(계층적 분류 최종 결과 없음: 아직 끝나지 않았거나 실패)"]
    base = {"3stage_hier": "직접 3단계 w=0.5: 0.730 / F1 0.674", "5stage_hier": "직접 5단계 w=0.5: 0.601 / F1 0.494"}
    return [f"- {n}: 정확도 {a} / macro F1 {f}  (비교: {base.get(n, '-')})" for n, a, f in found]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(OUT, "results.jsonl"))
    ap.add_argument("--output", default=os.path.join(OUT, "REPORT.md"))
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.input)] if os.path.exists(args.input) else []
    L = ["# 밤샘 실험 보고서 (A/B/C + 계층적 분류)", "",
         f"기준(기존 5단계 모델 환산): 4단계 정확도/κ = {BASE['4c'][0]:.3f} / {BASE['4c'][1]:.3f}, "
         f"5단계 = {BASE['5c'][0]:.3f} / {BASE['5c'][1]:.3f}", LIT, ""]

    if not rows:
        L.append("실험 결과가 없습니다(전부 실패했을 가능성). full.log를 확인하세요.")
    else:
        L += ["## 전체 결과 (정확도 / κ)", "",
              "| 실험 | 지연 | 파라미터 | 5단계 | 4단계 | 3단계 | 2단계 | 소요(분) |", "|---|---|---|---|---|---|---|---|"]
        flat = []
        for r in rows:
            for kk, m in r["eval"].items():
                lat = int(kk[1:]) * 30
                L.append(f"| {r['name']} | {lat}초 | {r['params']:,} | {fmt(m['5c'])} | {fmt(m['4c'])} | "
                         f"{fmt(m['3c'])} | {fmt(m['2c'])} | {r['minutes']} |")
                flat.append((r["name"], lat, m))

        def get(name, k):
            for n, lat, m in flat:
                if n == name and lat == k * 30:
                    return m
            return None

        L += ["", "## 효과 분리 (4단계 κ 변화, 같은 지연 기준)", ""]
        a0 = get("A0_last_k0_h64", 0)
        pairs = [("A: 미래 3에폭 문맥(A1) vs A0", get("A1_pos_k3_h64", 3), a0),
                 ("A: 미래 10에폭 문맥(A2) vs A0", get("A2_pos_k10_h64", 10), a0),
                 ("A: seq2seq(A3, 지연0) vs A0", get("A3_s2s_h64", 0), a0),
                 ("A: seq2seq 지연90초 vs A0", get("A3_s2s_h64", 3), a0),
                 ("B: 밤 단위 정규화 vs A3 (지연90초)", get("B1_s2s_h64_pernight", 3), get("A3_s2s_h64", 3)),
                 ("C1: 2층 h128 vs A3 (지연90초)", get("C1_s2s_bigru_h128_l2", 3), get("A3_s2s_h64", 3)),
                 ("C2: TCN+BiGRU vs A3 (지연90초)", get("C2_s2s_tcnbigru_h128", 3), get("A3_s2s_h64", 3)),
                 ("C3: 2층 h256 vs A3 (지연90초)", get("C3_s2s_bigru_h256_l2", 3), get("A3_s2s_h64", 3))]
        for label, new, old in pairs:
            if new and old:
                d = new["4c"]["kappa"] - old["4c"]["kappa"]
                L.append(f"- {label}: κ {old['4c']['kappa']:.3f} -> {new['4c']['kappa']:.3f} ({d:+.3f})")
            else:
                L.append(f"- {label}: 결과 없음")

        causal = [(n, m) for n, lat, m in flat if lat == 0]
        anyk = [(f"{n}@{lat}초", m) for n, lat, m in flat]
        bc = max(causal, key=lambda t: t[1]["4c"]["kappa"])
        ba = max(anyk, key=lambda t: t[1]["4c"]["kappa"])
        L += ["", "## 최고 구성", "",
              f"- 실시간(지연 0, 과거만): **{bc[0]}** 4단계 {fmt(bc[1]['4c'])}, 5단계 {fmt(bc[1]['5c'])}",
              f"- 지연 허용(후향 분석 포함): **{ba[0]}** 4단계 {fmt(ba[1]['4c'])}, 5단계 {fmt(ba[1]['5c'])}",
              f"- 기준 대비 4단계 κ: {BASE['4c'][1]:.3f} -> {ba[1]['4c']['kappa']:.3f} ({ba[1]['4c']['kappa'] - BASE['4c'][1]:+.3f})"]

    L += ["", "## 계층적 분류 (Wake/Sleep 게이트 + 세부 분류)", ""] + hier_summary()
    L += ["", "## 주의", "",
          "- 모두 HF 데이터셋(PSG 유래 심박·호흡) 기준이며 mmWave 실측 정확도가 아닙니다.",
          "- 지연>0은 미래 문맥을 쓰므로 그만큼 판정이 늦어집니다(30초×k). 밤 단위 정규화는 한 밤 전체 통계를 써서 후향(아침 리포트) 용도입니다.",
          "- 단일 시드, 2~4에폭 학습이라 ±0.01 안팎 차이는 노이즈일 수 있습니다."]
    open(args.output, "w").write("\n".join(L) + "\n")
    print(f"저장: {args.output}")


if __name__ == "__main__":
    main()
