# I2I-StyleGuide

**MM-DiT에서 선택적 I2I 어텐션 교체와 텍스트 가이던스를 이용한 화풍 제어**

SD3.5 Medium으로 같은 장면을 우키요에·인상주의·표현주의로 그릴 때, 원본 배치를 얼마나 유지하면서 화풍을 바꿀 수 있을까? 이 실험은 원본의 **이미지 간 어텐션 점수(I2I logits)**만 타깃에 옮기고 **스타일 텍스트에 따른 예측 차이**의 세기를 조절한다. 생성 시 입력은 콘텐츠 프롬프트, 스타일 접두어와 시드이며, 추가 학습이나 외부 스타일 참조 이미지는 사용하지 않는다.

## 세 화풍 비교 · 시드 42

같은 콘텐츠 15개에 시드 42를 고정하고, 각 화풍에 대해 Original, Prefix Only, QiKi 0.4, Fusion A/B/C를 측정했다. 지표는 각 이미지의 목표 화풍 분류 점수와 해당 콘텐츠 원본 대비 DINO 구조오차다. [화풍별 결과표와 비교 그림 12장](results/seed42/README.md) · [전체 측정값 270개](results/seed42/scores.csv)

## 우키요에 파일럿 · 3시드

우키요에 파일럿은 **고양이·해바라기·호숫가 집·사과·강아지·연을 날리는 아이 × 시드 42, 123, 777**의 18쌍이다. 표는 같은 18쌍의 평균이다. Fusion C는 접두어만 사용한 조건과 스타일 점수가 비슷했고(65.68 대 65.80) DINO 구조오차는 43.3% 낮았다. QiKi 0.4와 비교하면 Fusion C의 스타일 점수가 26.89점 높았지만 구조오차도 2.223 커졌다.

| 조건 | 초기 28스텝 중 구조 제어 | 스타일 점수 ↑ | DINO 구조오차 ↓ |
|---|---|---:|---:|
| Prefix Only | 없음 | 65.80 | 9.805 |
| QiKi 0.4 | 이미지 Q·K, 처음 11스텝 | 38.79 | 3.339 |
| I2I Only 0.4 | 스타일 조건 분기의 I2I, 처음 11스텝 | 55.90 | 4.359 |
| Fusion A · λ 2 | 세 타깃 분기의 I2I, 처음 11스텝 | 8.40 | 2.635 |
| Fusion B · λ 4 | 동일 | 35.17 | 4.269 |
| **Fusion C · λ 6** | 동일 | **65.68** | **5.562** |
| 세 분기 CFG 대조군 · λ 7 | 동일 | 64.10 | 5.685 |

**아래 그림은 별도로 구성한 시드 42 예시다.** 첫 15개 콘텐츠 중 Fusion C와 QiKi 0.4의 스타일 점수 차이가 가장 큰 다섯 개를 골랐다. 고양이는 0.11에서 98.89로 올랐고, 호숫가 집처럼 QiKi만으로도 점수가 높은 사례는 이 그림에 들지 않는다. 모든 예시는 15개 비교 그림에서 볼 수 있다.

![시드 42에서 QiKi 대비 Fusion C의 스타일 점수가 가장 크게 오른 다섯 프롬프트](final_images/ukiyoe_s42_top5_fusion_c_gain_vs_qiki04.jpg)

[프롬프트 1–5](final_images/ukiyoe_s42_prompts_01-05.jpg) · [프롬프트 6–10](final_images/ukiyoe_s42_prompts_06-10.jpg) · [프롬프트 11–15](final_images/ukiyoe_s42_prompts_11-15.jpg)

## 방법

1. 같은 시드의 초기 노이즈에서 콘텐츠 원본과 편집 타깃을 함께 생성한다. Fusion A/B/C는 24개 joint-attention 블록에서 처음 11/28스텝 동안 같은 레이어·스텝의 **콘텐츠 조건 원본** I2I logits를 사용한다.
2. 빈 프롬프트, 콘텐츠, 콘텐츠+스타일 세 타깃 분기에서 softmax 이전의 이미지 쿼리 × 이미지 키 영역만 교체한다. 텍스트 관련 logits와 타깃 V는 유지한다. joint softmax는 교체 후 계산하므로 같은 이미지 쿼리 행의 텍스트 가중치도 달라질 수 있다. MMDiT-X의 별도 이미지 self-attention은 기본 경로를 사용한다.
3. 같은 타깃 latent와 timestep에서 얻은 세 velocity를 다음과 같이 결합해 FlowMatch Euler 스케줄러에 전달한다.

```text
v = v_empty + 7 × (v_content − v_empty)
            + λ × (v_content+style − v_content)
```

λ는 전체 28스텝에 적용한다. 같은 분기 설정에서 λ=7이면 일반 CFG 식과 같다. 기존 I2I Only는 치환을 받는 분기가 달라 별도 대조군이다. 스타일 방향에는 구도나 객체 특징의 변화도 섞일 수 있다.

## 실행

Linux, Python 3.11, CUDA 환경에서 실행한다. 실험 GPU는 RTX A6000 48 GB였다. 저장소를 복제한 뒤 루트에서 아래 명령을 실행한다. SD3.5 Medium은 모델 사용 권한이 있는 Hugging Face 계정 또는 로컬 체크포인트가 필요하다.

```bash
cd I2I-StyleGuide
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

git clone https://github.com/SNU-VGILab/exploring-mmdit.git exploring-mmdit
git -C exploring-mmdit checkout --detach 41b626d7c446e3f0bdc88456f8424145e4aacec6
git -C exploring-mmdit apply ../patches/region-attention.patch

# 한 프롬프트에서 원본, 접두어, QiKi 0.4, Fusion A/B/C를 비교
python src/evaluate.py --start 1 --end 1 --seed 42

# 공개 그림에 쓰인 15개 콘텐츠
python src/evaluate.py --start 1 --end 15 --seed 42
```

프롬프트 번호는 1부터 시작한다. 실행기는 프롬프트별 가로 비교 JPG와 실측 CSV를 `outputs/`에 저장한다. 화풍별 접두어는 각각 `in ukiyo-e style, `, `in impressionist style, `, `in expressionist style, `이다. 모델은 512×512, BF16으로 구동한다. 로컬 가중치를 쓸 때는 `--model`, `--clip-dir`, `--dino-dir` 옵션으로 각 스냅샷 디렉터리를 지정한다. [콘텐츠 프롬프트](prompts.json) · [어텐션 및 가이던스 구현](src/guidance.py) · [평가 코드](src/evaluate.py)

세 화풍을 같은 조건으로 생성하고 그림과 표를 만들려면 위에서 설정한 같은 환경에서 실행한다.

```bash
for style in ukiyoe impressionism expressionism; do
  python src/evaluate.py --style "$style" --seed 42 --start 1 --end 15 --output "outputs/three_styles/$style"
done
python src/report_styles.py
```

## 평가 지표와 해석

- **스타일 점수**는 L2 정규화한 CLIP ViT-B/32 이미지 특징에 ArtBench 10개 화풍 분류기를 적용한 목표 화풍 클래스 확률 × 100이다. 클래스 점수는 소재에 민감하다. 예컨대 사과에는 판화 같은 선이 드러나도 분류 점수가 낮을 수 있다.
- **DINO 구조오차**는 DINO ViT-S/16 마지막 블록의 패치 키를 정규화해 얻은 자기유사도 행렬과 원본 행렬 사이의 평균제곱차 × 100이다. 값이 작을수록 원본의 패치 간 관계가 가깝다.

## 관련 연구

이미지 Q/K 교체와 MM-DiT 어텐션 구현은 Shin 등의 *Exploring Multimodal Diffusion Transformers for Enhanced Prompt-based Image Editing*에서 출발했다. 이 저장소에서는 같은 원본 I2I 점수를 타깃 세 분기에 적용하고, 텍스트 가이던스 강도에 따른 스타일·구조 변화를 측정한다. [ICCV 2025 논문](https://openaccess.thecvf.com/content/ICCV2025/html/Shin_Exploring_Multimodal_Diffusion_Transformers_for_Enhanced_Prompt-based_Image_Editing_ICCV_2025_paper.html) · [원저자 구현](https://github.com/SNU-VGILab/exploring-mmdit)

여러 조건의 확산 예측을 조합하는 선행연구로 Liu 등의 *Compositional Visual Generation with Composable Diffusion Models*가 있다. [ECCV 2022 논문](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/6940_ECCV_2022_paper.php)

## 네 화풍 일반화 실험

우키요에, 아이그림, 스케치, 수채화를 기존 콘텐츠 프롬프트 1–15와 시드 42로 비교한다. 생성기는 기존 6조건, 512×512, 28스텝, CFG 7을 사용한다.

| 화풍 | 실제 데이터셋 | 참조 디렉터리 이름 |
|---|---|---|
| 우키요에 | [ArtBench](https://github.com/liaopeiyuan/artbench) 우키요에 클래스 | `ukiyoe` |
| 아이그림 | [Meta Amateur Drawings](https://github.com/facebookresearch/AnimatedDrawings#amateur-drawings-dataset) | `amateur_drawings` |
| 스케치 | [DomainNet Sketch](https://ai.bu.edu/M3SDA/) | `domainnet_sketch` |
| 수채화 | [Watercolor2k](https://github.com/naoto0804/cross-domain-detection/tree/master/datasets) | `watercolor2k` |

CLIP ViT-B/32의 L2 정규화 이미지 특징으로 4클래스 로지스틱 회귀를 학습한다. 네 클래스의 학습 표본 수를 맞추고 75/25 층화 분할로 분류기를 검증한다. 생성 이미지에는 목표 클래스 확률 × 100과 원본 대비 DINO 구조오차를 기록한다. 기존 우키요에 표는 10클래스 ArtBench 분류기, 이번 표는 네 데이터셋으로 학습한 4클래스 분류기를 사용하므로 두 표의 확률은 평가 기준이 다르다.

```bash
python src/evaluate_generalization.py --references /path/to/style-datasets \
  --output outputs/generalization_classifier --start 1 --end 15 --seed 42
```

참조 경로 아래에는 위 네 디렉터리와 데이터셋 이미지가 있어야 한다. 생성 이미지를 압축하기 전에 평가하고, 각 프롬프트의 4화풍 × 6조건을 JPEG 한 장에 담는다. `scores.csv`, `summary.csv`, `classifier_samples.csv`, `classifier_metrics.json`에 정량 결과와 검증 기록을 저장한다.

[참조 이미지 유사도를 사용한 예비 파일럿](results/generalization/README.md)

### 분류기 추가 검증

`--classifier-only --held-out-from <classifier_samples.csv>`로 기존 검증 이미지를 고정한 채 분류기만 비교할 수 있다. 검증 이미지를 학습에서 제외하고 나머지 참조 이미지에서 클래스별 학습 표본 수를 맞춘다. 로지스틱 회귀의 규제 강도는 학습 이미지에 대한 5겹 층화 교차검증으로 고른다. `--multiview`는 중앙 크롭과 이미지 전체의 CLIP 특징을 결합하고, `--aux-clip-dir`은 두 번째 CLIP 인코더의 특징을 추가한다.

검증 이미지 48장에서 기존 ViT-B/32는 46장(95.8%)을 맞혔다. 클래스별 학습 이미지 수를 36장에서 68장으로 늘린 ViT-B/32, ViT-L/14, 두 인코더 결합도 각각 46장을 맞혔다. 학습 표본을 추가한 ViT-B/32에서 스케치 정답은 10/12에서 11/12로 늘었고 아이그림 정답은 12/12에서 11/12로 줄었다.

## WikiArt·수채화·클립아트 일반화 구성

`--style-set wikiart-clipart`는 [공유 콘텐츠 프롬프트 15개](prompts_wikiart_clipart.json), 시드 42, 6조건으로 다음 네 화풍을 비교한다. 프롬프트는 Watercolor2k와 Clipart1k에 공통으로 있는 사람, 고양이, 개, 새, 자전거, 자동차를 소재로 사용한다. 각 장면에는 위치와 배치를 비교할 수 있는 배경 요소를 넣었다.

| 화풍 | 분류기 데이터셋 | 참조 디렉터리 |
|---|---|---|
| 우키요에 | WikiArt `Ukiyo_e` | `ukiyoe` |
| 입체주의 | WikiArt `Cubism` | `cubism` |
| 수채화 | Watercolor2k | `watercolor2k` |
| 클립아트 | Clipart1k | `clipart` |

학습·검증에 쓸 이미지를 참조 디렉터리에 준비한 뒤 아래 명령을 실행한다. WikiArt 우키요에 표본도 이 실험의 참조 경로에 넣는다. 각 프롬프트의 4화풍 × 6조건을 JPEG 한 장으로 저장한다.

```bash
python src/evaluate_generalization.py --style-set wikiart-clipart \
  --references /path/to/style-references \
  --output outputs/wikiart_clipart --start 1 --end 15 --seed 42
```


## WikiArt 다섯 화풍 파일럿

우키요에, 점묘주의, 아르누보, 로코코, 낭만주의를 [프롬프트 5개](prompts_wikiart_5.json)와 시드 42에서 비교한다. 콘텐츠는 기존 목록의 1·3·4·11·14번이다. WikiArt 작가 분리를 적용해 화풍당 24장으로 CLIP 분류기를 학습하고 8장으로 검증한다. 결과는 프롬프트당 5화풍 × 6조건 JPEG 한 장으로 저장한다.

```bash
python src/evaluate_generalization.py --style-set wikiart-5 \
  --references /path/to/wikiart-references \
  --held-out-from /path/to/reference_sources.csv \
  --output outputs/wikiart_5 --seed 42
```

### 로코코 제외 및 판단 보류

`--style-set wikiart-4`는 같은 프롬프트 5개에서 우키요에, 점묘주의, 아르누보, 낭만주의를 비교한다. 최상위 클래스 확률이 50% 미만이거나 1·2위 확률 차이가 10%p 미만인 경우, 분류기 결정을 `abstain`으로 표시한다. 목표 화풍 점수와 DINO 구조오차는 보류 여부와 함께 모든 생성 조건에 기록한다. 검증에서는 판정한 표본의 정확도와 전체 표본 중 판정한 비율을 함께 기록한다. 참조 목록에는 해당 네 화풍만 포함한다.

## Watercolor2k·Comic2k 두 스타일 비교

`--style-set watercolor-comic`은 수채화와 만화체를 [공통 소재 프롬프트 5개](prompts_watercolor_comic.json)와 시드 42에서 비교한다. 프롬프트는 고양이, 개, 새, 자전거, 사람을 한 번씩 포함한다. 데이터셋별로 공식 학습 분할에서 50장, 테스트 분할에서 20장을 추출해 두 클래스 CLIP 분류기를 학습·검증한다. 1위 확률 50%와 1·2위 차이 10%p를 판단 보류 기준으로 사용한다. 각 프롬프트는 2스타일 × 6조건 합본 JPEG 한 장으로 저장한다.

```bash
python src/evaluate_generalization.py --style-set watercolor-comic \
  --references /path/to/style-references \
  --held-out-from /path/to/reference_sources.csv \
  --output outputs/watercolor_comic --seed 42
```

`--style-set watercolor-comic-independent`는 같은 생성 조건에 별도의 2클래스 CLIP 분류기를 적용한다. Watercolor2k 분류기는 수채화와 기타, Comic2k 분류기는 만화체와 기타를 판정한다. 기타는 다른 대상 데이터셋의 표본 절반과 WikiArt 다섯 화풍 표본 절반으로 구성했다. 실제 대상과 기타 각각 공식 분할을 유지해 학습 50장과 검증 20장을 사용한다. 참조 폴더의 각 대상 디렉터리 안에 대상 라벨과 `other` 이미지 디렉터리, `reference_sources.csv`를 둔다. 생성 이미지의 목표 점수는 각 분류기가 사용한 기타 표본에 의존하므로, 데이터셋별로 조건 간 차이를 해석한다.

## 흑연 연필 스케치

`--style-set graphite-sketch`는 공유 프롬프트 5개와 시드 42에서 연필 스케치를 평가한다. 클리블랜드 미술관 공개 컬렉션의 흑연 드로잉을 목표 클래스로 사용하고, 같은 컬렉션의 잉크·목탄 드로잉을 기타 클래스로 사용한다. 각 클래스 학습 50장과 검증 20장을 사용하며, 학습과 검증에는 서로 다른 작가의 작품이 들어간다. 참조 경로 아래 `graphite_sketch/` 안에 `graphite_sketch/`, `other/`, `reference_sources.csv`를 둔다. 생성 결과는 프롬프트당 JPEG 한 장에 저장한다. [컬렉션 API](https://openaccess-api.clevelandart.org/)

## DomainNet Sketch 연필 스케치 재평가

`--style-set domainnet-pencil`은 기존 DomainNet Sketch 데이터셋으로 돌아가 공유 프롬프트 5개·시드 42·6조건을 비교한다. 고양이, 개, 새, 자전거, 요가 소재별로 공식 cleaned 학습 분할에서 10장, 테스트 분할에서 4장을 사용한다. 요가 클래스는 인물 표본으로 사용한다. 생성 프롬프트는 흑백 연필 스케치를 요청하고, DomainNet의 스케치 라벨은 개별 작품의 연필 사용 여부를 표시하지 않는다. 독립 CLIP 분류기의 기타 클래스는 Comic2k와 WikiArt 작품으로 구성한다.

## 전체 일반화 실험 · 15프롬프트 × 3시드

`--style-set full-generalization`은 [공통 15개 프롬프트](prompts_wikiart_clipart.json)와 시드 42, 123, 777을 사용한다. WikiArt의 우키요에·점묘주의·아르누보·낭만주의에는 작가를 분리한 WikiArt 전용 4클래스 분류기를 적용한다. Watercolor2k, Comic2k, DomainNet Sketch에는 각 데이터셋의 목표 스타일과 기타를 구분하는 독립 CLIP 분류기를 적용한다. 분류기 학습·검증 표본은 각 파일럿의 고정 목록을 사용한다.

```bash
python src/evaluate_generalization.py --style-set full-generalization \
  --references /path/to/dataset-references \
  --output outputs/full_generalization --seeds 42 123 777
python src/report_full_generalization.py --source outputs/full_generalization
```

참조 경로 아래 `wikiart`, `watercolor2k`, `comic2k`, `domainnet_sketch` 디렉터리를 둔다. 각 디렉터리에는 해당 클래스별 이미지 폴더와 `reference_sources.csv`가 들어간다. 프롬프트와 시드 한 쌍마다 7화풍 × 6조건 합본 JPEG 한 장과 점수를 저장한다. 전체 조건은 측정값 1,890개와 합본 45장이다. 화풍 점수는 각 데이터셋 안에서 기준 방법과 비교한다.

### 전체 일반화 실험 결과

[정량 결과표 PDF](results/full_generalization/paper_quantitative_horizontal.pdf) · [전체 1,890개 측정값](results/full_generalization/scores.csv) · [조건별 평균](results/full_generalization/aggregate.csv) · [대응 비교](results/full_generalization/paired.csv) · [45개 비교 이미지 및 분류기 검증 기록](results/full_generalization/)

정성 비교 (시드 42, Original / Prefix Only / QiKi 0.4 / Fusion C) · [고양이](results/full_generalization/paper_qualitative_prompt01_cat_with_prefix.png) · [개](results/full_generalization/paper_qualitative_prompt02_dog_with_prefix.png) · [새](results/full_generalization/paper_qualitative_prompt03_bird_with_prefix.png) · [자전거](results/full_generalization/paper_qualitative_prompt04_bicycle_with_prefix.png)
