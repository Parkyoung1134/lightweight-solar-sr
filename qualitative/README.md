# 정성 비교 패널

동일 샘플의 GT, SwinIR 6×RSTB, 4×RSTB+Detail, 3×RSTB+HBCT+Detail, HBCT Solar 출력을 비교합니다. 샘플 ID 21·87·2258·4224는 패널을 간결하게 보여주기 위해 고정한 예시이며 전체 데이터셋을 대표하는 통계 표본이라는 뜻은 아닙니다. 원본 PNG 경로는 [`image_sources.csv`](image_sources.csv)에 기록했습니다.

| 샘플 ID | 비교 패널 |
|---:|---|
| 21 | ![샘플 21](sample_21.png) |
| 87 | ![샘플 87](sample_87.png) |
| 2258 | ![샘플 2258](sample_2258.png) |
| 4224 | ![샘플 4224](sample_4224.png) |

각 원본 PNG는 모델별 출력값을 따로 min-max 정규화한 inferno 이미지입니다. 패널은 구조나 질감의 육안 확인용이며 색상으로 절대 강도를 비교할 수 없습니다.
