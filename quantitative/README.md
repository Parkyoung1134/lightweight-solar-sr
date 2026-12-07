# 정량 평가 데이터

| 파일 | 내용 |
|---|---|
| `summary.csv` | 4,225개 샘플 테스트를 완료한 실행 12개의 로그 최종 평균 |
| `per_image.csv` | 같은 12개 실행의 샘플별 PSNR·SSIM·RMSE·MAE, 총 50,700행 |
| `source_manifest.csv` | 확인한 로그 15개 전체의 상태, 원래 경로, SHA-256, 모델 및 데이터 경로 |

`summary.csv`의 원점수는 로그의 `Final average metrics`를 그대로 옮겼습니다. `per_image.csv`는 `🔍 <ID>: PSNR=...` 행의 소수 6자리 표시값입니다. 이 표시값을 다시 평균하면 로그 최종 평균과 약 1e-8 수준의 반올림 차이가 납니다.

비교에서 빠진 로그 3개는 `source_manifest.csv`에 남겼습니다. 2개는 동일 테스트의 정상 4,225행보다 많은 8,147행을 기록해 중복/범위가 불명확하고, 1개는 최종 평균 없이 중단됐습니다. 모든 CSV는 [`../scripts/build_evidence.py`](../scripts/build_evidence.py)로 재생성할 수 있습니다.
