# RSTB·HBCT·Detail Branch 태양 영상 초해상도 실험

이 폴더는 BasicSR에서 수행한 태양 영상 ×5 초해상도 실험의 **코드 스냅샷, 설정, 정량 평가, 정성 비교**를 함께 보관합니다. 원본 데이터와 체크포인트는 용량 때문에 포함하지 않았으며, CSV는 로컬 테스트 로그에서 직접 추출했습니다. 원본 로그의 위치와 SHA-256은 [`quantitative/source_manifest.csv`](quantitative/source_manifest.csv), 복사한 코드·설정 파일의 출처와 SHA-256은 [`snapshot_manifest.csv`](snapshot_manifest.csv)에 기록했습니다.

## 연구 구성

입력은 1채널 40×40 저해상도 영상, 목표는 200×200 고해상도 영상입니다. 핵심 구조는 다음과 같습니다.

```text
LR → shallow convolution → 3× RSTB → 1× HBCT → global residual
                                      ↘ detail branch + learnable gate ↗
                                   → PixelShuffle ×5 → SR
```

- **RSTB**: SwinIR의 Residual Swin Transformer Block으로 장거리 문맥을 추출합니다.
- **HBCT**: 마지막 스테이지에서 Swin 블록과 공간 주의/국소 특징 처리를 결합합니다. 실험에는 일반형과 Solar 변형이 있습니다.
- **Detail Branch**: 별도 합성곱 경로로 세부 특징을 만들고 학습 가능한 게이트를 통해 주 경로에 더합니다.
- **비교군**: 4×RSTB+Detail Branch는 HBCT를 제거한 구조 비교군입니다. 순정 SwinIR 6×RSTB와 EDSR·RCAN은 참고 기준선입니다.

실제 클래스와 구현은 [`code/`](code/README.md), 학습·테스트 설정은 [`configs/`](configs/README.md)에 있습니다. `SwinIRHBCTSkipChannelDetail`(2×RSTB+2×HBCT+Detail)도 코드와 테스트 설정을 보관했으나, 이 폴더에서 확인한 완결된 테스트 로그에는 해당 구조의 점수가 없으므로 아래 수치 표에는 넣지 않았습니다.

## 정량 결과

아래 값은 동일한 `solar_v3/test_lr.npy`, `test_hr.npy`의 **4,225장**, ×5, `crop_border=5`, 비 Y 채널 평가를 완료한 로그에서 가져왔습니다. PSNR·SSIM은 높을수록, RMSE·MAE는 낮을수록 좋습니다. 모든 실행의 원값은 [`quantitative/summary.csv`](quantitative/summary.csv), 이미지별 값은 [`quantitative/per_image.csv`](quantitative/per_image.csv)에 있습니다.

| 실험 | PSNR ↑ | SSIM ↑ | RMSE ↓ | MAE ↓ |
|---|---:|---:|---:|---:|
| SwinIR 6×RSTB | 38.0212 | 0.910789 | 5.7205 | 3.9388 |
| 4×RSTB + Detail | 38.0541 | 0.910819 | 5.7090 | 3.9078 |
| 3×RSTB + 1×HBCT + Detail (`55016`) | 38.0589 | 0.910931 | 5.7037 | 3.9048 |
| 3×RSTB + 1×HBCT + Detail (`latest`) | 38.0598 | 0.910951 | 5.7030 | 3.9054 |
| 3×RSTB + HBCT Solar | 38.0471 | 0.910721 | 5.7122 | 3.9055 |
| ESA only 설정 | 38.0619 | 0.910955 | 5.7028 | 3.9023 |
| `ours_real` 최신 체크포인트 | 38.0647 | 0.910948 | 5.7010 | 3.9018 |

`55016` 체크포인트와 4×RSTB 비교군의 관측 차이는 PSNR **+0.0047 dB**, RMSE **−0.0053**입니다. 학습 설정, 체크포인트 선택 및 학습 시점까지 통제한 단일 요인 실험이라는 증거는 없으므로 이 차이를 HBCT만의 인과 효과로 단정하지 않습니다. `ours_real`의 `net_g_59800.pth`와 `net_g_latest.pth` 테스트는 로그상 최종 지표가 동일합니다. 중복 결과를 독립 반복으로 세지 않았습니다.

이전 HBCT 개선 실험의 [당시 요약](notes/historical_hbct_summary.md)은 다른 비교 맥락의 39점대 결과를 담고 있습니다. 위 38점대 SolarTest 결과와 섞어 순위를 매기지 않았습니다.

## 정성 비교

[`qualitative/`](qualitative/README.md)에 GT와 네 모델의 같은 샘플 ID를 나란히 배치한 패널 4장과 이미지 출처 CSV가 있습니다. 이 PNG는 원래 평가 코드가 각 영상의 최소·최대값으로 **개별 정규화**한 inferno 시각화입니다. 따라서 패널의 색상 강도를 절대 물리량 차이로 해석하지 말고, 수치 비교에는 위 CSV를 사용하세요.

## 재생성 및 재현 조건

저장소 루트에서 다음 명령으로 로그 기반 CSV와 패널을 다시 만듭니다.

```bash
python research/RSTB_HBCT_Detail_Branch/scripts/build_evidence.py
```

이 폴더만 별도 저장소로 복제한 경우에는 `python scripts/build_evidence.py --source-root /path/to/BasicSR`를 사용합니다. 필요한 로컬 입력은 BasicSR `results/`의 원본 테스트 로그·PNG이며, 패널 생성에는 Pillow가 필요합니다. 모델을 다시 테스트하려면 `solar_v3`의 원본 NumPy 데이터와 해당 `.pth` 체크포인트, BasicSR 환경이 별도로 필요합니다. 복사한 YAML의 데이터 절대 경로와 체크포인트 경로는 사용 환경에 맞춰 수정해야 합니다. 대용량 원본 데이터·모델 가중치·전체 4,225장 PNG는 Git 폴더에 넣지 않았습니다.

## 출처 및 라이선스

기반 코드는 [BasicSR](https://github.com/XPixelGroup/BasicSR)과 [SwinIR](https://github.com/JingyunLiang/SwinIR)의 구현을 포함합니다. 해당 라이선스와 고지는 [`licenses/`](licenses/)에 보관했습니다. 이 연구의 설정·결과 CSV·시각화 자료는 이 저장소의 실험 기록입니다.
