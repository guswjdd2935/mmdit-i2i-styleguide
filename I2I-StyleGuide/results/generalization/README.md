# 신규 화풍 일반화 파일럿

기존 콘텐츠 프롬프트 5번 `A person walking through a forest`를 사용한다. 세 화풍 모두 동일한 프롬프트와 시드 42, 123, 777에서 Original, Prefix Only, QiKi 0.4, Fusion A/B/C를 비교한다. 생성 설정은 SD3.5 Medium, 512×512, 28스텝, CFG 7이다.

평가에는 화풍별 실제 이미지 12장을 사용했다. Meta는 공개 이미지 아카이브의 첫 12개 PNG, DomainNet은 cleaned test의 `yoga` 클래스, Watercolor2k는 공식 test에서 `person` 라벨이 붙은 이미지를 사용했다. DomainNet은 정렬한 해당 클래스 경로에서 시드 42로 비복원 추출했고, Watercolor2k는 정렬한 test ID를 시드 42로 섞은 후 조건에 맞는 첫 12개를 골랐다. [참조 표본 ID](references.csv) · 재평가할 때는 표본 ID로 원본을 확보하고 생성기에 `--save-individual`을 지정한다.

세 표본 집합의 공통점은 인물의 존재다. 특히 DomainNet의 요가 자세와 배경은 생성 장면의 산책 자세 및 숲과 일치하지 않는다. CLIP 유사도는 이 소재 차이에도 영향을 받는다. 세 시드 모두 같은 장면을 사용했으므로 장면 수준의 일반화는 평가 범위에 포함되지 않는다.

[실행 및 평가 방법](../../README.md#신규-화풍-일반화-실험)

## 세 시드 평균

각 셀은 원본 대비 참조 CLIP 코사인 유사도 변화(↑)와 DINO 구조오차(↓)다. Original은 두 값이 모두 0이다.

| 데이터셋 | Prefix Only | QiKi 0.4 | Fusion A | Fusion B | Fusion C |
|---|---:|---:|---:|---:|---:|
| Meta Amateur Drawings | +0.1078 / 7.986 | +0.0963 / 5.236 | +0.0173 / 4.144 | +0.0619 / 4.531 | +0.0760 / 5.505 |
| DomainNet Sketch | +0.0096 / 6.511 | −0.0076 / 5.354 | −0.0050 / 3.766 | +0.0028 / 4.482 | +0.0224 / 5.398 |
| Watercolor2k | +0.1072 / 9.217 | +0.0990 / 5.166 | +0.0557 / 3.056 | +0.1089 / 5.179 | +0.1044 / 6.651 |

아이그림에서는 Fusion B가 QiKi보다 구조오차가 낮았고 참조 유사도도 낮았다. 스케치에서는 Fusion B가 QiKi 대비 두 지표를 평균 기준으로 모두 개선했다. 수채화에서는 Fusion B가 Prefix Only와 비슷한 참조 유사도에서 구조오차를 44% 줄였다.

[전체 54개 측정값](scores.csv) · [조건별 평균](summary.csv) · [같은 시드끼리 비교한 차이](paired.csv)
