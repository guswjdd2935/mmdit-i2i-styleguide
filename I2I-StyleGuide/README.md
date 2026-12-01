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
