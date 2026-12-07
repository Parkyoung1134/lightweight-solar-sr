# 코드 스냅샷

이 파일들은 패키징 시점의 작업 트리에서 복사했습니다. 원본 위치는 `basicsr/archs/`, `basicsr/data/`, `basicsr/losses/`입니다. 실행할 때는 저장소의 원래 위치에 있는 코드와 BasicSR 패키지를 사용하세요.

| 파일 | 역할 |
|---|---|
| `swinir_arch.py` | 기본 SwinIR 및 RSTB |
| `swinir3hbct1_arch.py` | `SwinIRR3HBCT1`, `SwinIRR4RSTB`, Detail Branch |
| `swinir3hbct1_solar_arch.py` | 태양 영상용 HBCT 변형 |
| `swinir_hbct_skip_channel_detail_arch.py` | 2×RSTB + 2×HBCT + Detail Branch 구현 |
| `numpy_paired_dataset.py` | NumPy LR/GT 페어 데이터셋 |
| `gradient_consistency_loss.py` | 학습에 사용한 gradient consistency loss |

구현 파일은 저장소의 나머지 BasicSR 모듈을 import하므로 이 디렉터리만 단독 실행되는 패키지는 아닙니다.
