# 설정 스냅샷

- `train/train_4rstb.yml`: 4×RSTB + Detail 비교군
- `train/train_v1.yml`, `train/train_v2.yml`: RSTB·HBCT·Detail 실험
- `train/ours.yml`, `train/ours_esa_only.yml`: 후속 설정
- `test/test_4rstb.yml`, `test/test_hbct3.yml`, `test/test_hbct.yml`, `test/test_swinir_baseline.yml`, `test/ours.yml`: 해당 평가 설정

YAML은 원본 경로·당시 체크포인트 지정 상태 그대로 보존했습니다. 실제 점수와 사용 체크포인트의 결합은 설정 파일명만으로 추정하지 말고 [`../quantitative/summary.csv`](../quantitative/summary.csv)의 `checkpoint`와 `source_log` 열을 확인하세요. 일부 실험은 로그만 남아 있어 이 설정 스냅샷이 정확히 그 실행 명령임을 보증하지 않습니다.
