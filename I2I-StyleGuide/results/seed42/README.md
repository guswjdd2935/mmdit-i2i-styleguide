# 세 화풍 비교 · 시드 42

동일한 콘텐츠 15개, 시드 42, 512×512, 28스텝, CFG 7. 표에는 목표 화풍의 CLIP–ArtBench 분류 점수(↑)와 원본 대비 DINO 구조오차(↓)를 함께 표시했다. Fusion A/B/C는 처음 11스텝에 같은 I2I 제어를 적용하고 스타일 계수만 2/4/6으로 달리했다.

| 조건 | 우키요에 · 스타일 / DINO | 인상주의 · 스타일 / DINO | 표현주의 · 스타일 / DINO |
|---|---:|---:|---:|
| Original | 0.15 / 0.000 | 8.61 / 0.000 | 2.00 / 0.000 |
| Prefix Only | 76.63 / 9.963 | 37.09 / 8.050 | 10.19 / 7.670 |
| QiKi 0.4 | 55.26 / 4.065 | 34.02 / 2.445 | 5.47 / 2.290 |
| Fusion A | 10.65 / 3.123 | 17.63 / 2.670 | 1.90 / 2.475 |
| Fusion B | 60.44 / 5.061 | 31.34 / 3.591 | 8.11 / 3.476 |
| Fusion C | 75.11 / 6.235 | 39.09 / 4.356 | 5.92 / 4.325 |

## Fusion C와 QiKi 0.4의 대응 비교

| 화풍 | 스타일 차이 | DINO 차이 | 스타일 상승 | 구조오차 감소 | 두 지표 동시 개선 |
|---|---:|---:|---:|---:|---:|
| 우키요에 | +19.84 | +2.169 | 11/15 | 0/15 | 0/15 |
| 인상주의 | +5.07 | +1.911 | 10/15 | 1/15 | 1/15 |
| 표현주의 | +0.45 | +2.035 | 9/15 | 1/15 | 0/15 |

## 비교 그림

각 행은 같은 프롬프트이고, 열은 Original, Prefix Only, QiKi 0.4, Fusion A, B, C 순서다. 각 화풍의 상위 5개는 같은 15개 중 Fusion C − QiKi 0.4 스타일 점수 차이로 별도 선정했다. 평균 표에는 15개 모두가 들어간다.

| 화풍 | 전체 프롬프트 | 스타일 상승폭 상위 5개 |
|---|---|---|
| 우키요에 | [1–5](../../final_images/ukiyoe_s42_prompts_01-05.jpg) · [6–10](../../final_images/ukiyoe_s42_prompts_06-10.jpg) · [11–15](../../final_images/ukiyoe_s42_prompts_11-15.jpg) | [상위 5개](../../final_images/ukiyoe_s42_top5_fusion_c_gain_vs_qiki04.jpg) |
| 인상주의 | [1–5](../../final_images/impressionism/impressionism_s42_prompts_01-05.jpg) · [6–10](../../final_images/impressionism/impressionism_s42_prompts_06-10.jpg) · [11–15](../../final_images/impressionism/impressionism_s42_prompts_11-15.jpg) | [상위 5개](../../final_images/impressionism/impressionism_s42_top5_fusion_c_gain_vs_qiki04.jpg) |
| 표현주의 | [1–5](../../final_images/expressionism/expressionism_s42_prompts_01-05.jpg) · [6–10](../../final_images/expressionism/expressionism_s42_prompts_06-10.jpg) · [11–15](../../final_images/expressionism/expressionism_s42_prompts_11-15.jpg) | [상위 5개](../../final_images/expressionism/expressionism_s42_top5_fusion_c_gain_vs_qiki04.jpg) |

[전체 실측값](scores.csv) · [조건별 평균](summary.csv) · [대응 차이](paired.csv) · [화풍별 상위 5개](top5.csv)

평균은 시드 42에서 15개 프롬프트에 걸쳐 계산했다. 스타일 점수는 각 화풍에 대한 분류기 확률 × 100이며, 다른 시드에서의 변동은 이번 표의 측정 범위 밖이다.
