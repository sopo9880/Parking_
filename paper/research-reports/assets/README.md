# 보고서 시각 자료

[보고서 색인](../README.md)

## CCTV 발췌

G021 공간 대응 장면과 G026·G027 점유 검토 장면에서 단일 CCTV 패널 일부를 발췌했다. 원본 영상에서 공개용 PNG를 별도로 생성했다. 관제 프로그램의 외곽 화면을 자르고 얼굴·번호판이 있을 수 있는 구역, 차량 전면, 인접 구역을 불투명한 검정 픽셀로 덮었다. 세 공개용 사본을 각각 확인했다. 구역을 넓게 가려 일부 사진에는 통로와 화면 질감만 남는다.

이 사진은 보고서의 장면 맥락을 보여준다. 가려진 차량, 물리 바닥 경계, 새로운 입출차의 정확한 시각은 사진만으로 판정할 수 없다.

## 수치 그래프

| 그래프 | 근거와 단위 |
|---|---|
| [Local 지원 범위](local-coverage.svg) | 8 Local 확장 연구의 실제 지원 면과 미지원 UNKNOWN 면 |
| [Global 매핑 범위](mapping-coverage.svg) | 가시성 감사의 단일 및 다중 카메라 설정 수. 물리 매핑은 미검증 |
| [프레임 처리 지연](replay-latency.svg) | 5 Local 회귀 복구, 8 Local 확장, 품질 V2 전체 재생 기록의 p95. 각 실험 설정이 다름 |
| [게시 기한과 신선도](publication.svg) | 품질 V2+LOW의 전체 길이 페이싱. 예정 게시 123회 기준 |
| [상태별 누적 시간](state-duration.svg) | 8 Local 확장 최종 실행의 OCCUPIED, EMPTY, UNKNOWN 출력 합계. 단위는 면·초 |
| [변경 관측에 대한 검토 범위](review-scope.svg) | Polygon 사후평가에서 품질 V2+LOW 대비 직접 점유 SHADOW의 변경 5개. 출처와 판단 불가를 구분 |
| [Crop의 마스크 비율](crop-coverage.svg) | G021 공간 진단에서 기존 Crop 면적의 인접 면 차량 마스크 및 보행자 마스크 비율 |
| [G021 가림 전후 그래프](g021-fixed-crop-occlusion.png) | 기존 Crop 내 보행자와 왼쪽 차량 마스크, 두 분류 점수, 동결 품질 V2의 상태를 동일 PTS에 대조 |
| [YOLO26 검출기 비교](yolo26_latency_memory_state.png) | 동일 2,460프레임에서 세 ROI 검출 API p95, PyTorch GPU 메모리 최대치, 8 Local 상태 출력 시간 |
| [개발 정답 일치와 검출 속도](yolo26_development_matches_vs_speed.png) | 같은 직접 개발 표본 19개의 일치 수와 2,460프레임 검출 API p95 |

`yolo26_*_masks.png`는 같은 원본 프레임에서 모델이 낸 검출 상자와 마스크 윤곽선을 단색 바탕에 그린 도식이다. 빨간 십자가는 슬롯 기준점이며, 초록 표시는 G008의 검토 좌표 또는 G021의 정정된 왼쪽 차량 위치다.

초기화, 공간 대응, 차량 소유, 실시간 게시 및 현장 평가 도식은 여러 관련 보고서에서 공유한다. 도식에는 수치 성능을 표시하지 않는다.

| 그래프 | 근거와 단위 |
|---|---|
| [CPU 함수별 지연](cdi_cpu_profile.png) | 885~952초 134프레임의 함수별 자체 총 실행 초 |
| [실제 큐 대기와 프레임 처리](cdi_queue_latency.png) | 같은 원본에서 따로 측정한 기준·최적화 통합 실행의 PTS별 밀리초 |
| [G027 출차 근거](cdi_g027_departure.png) | 이동량, 잡음 보정 시간과 참조 영역 마스크 비율 |
| [검출 API와 점유 결과](cdi_detector_vs_occupancy.png) | 2,460프레임 검출 API p95 및 직접 개발 점유 19개 |
| [G027 배경 기준과 출차](dib_g027_calibration_and_departure.png) | 등록된 잡음 노출 시간, 검출 마스크 중첩 및 원본 PTS별 EMPTY 출력 |
| [G027 힌트 이전 안정성](dib_g027_prehint_stability.png) | 힌트 직전 승인 영상 비교. 기존 지지 영역의 밝기 MAE |
| [기존 최적화 엔진 반복 소크](dib_endurance_memory.png) | 새 프로세스 3회에서 원본 PTS별 RSS 및 Private Bytes |
| [동일 프로세스 내구성 메모리](sce_single_process_memory.png) | 동일 영상 6회 재생의 RSS, Private Bytes, CUDA 예약 |
| [Local CPU·GPU 확장성](sce_slot_scaling_cpu_gpu.png) | 캐시에서 상태 처리 p95와 실제 3 ROI 검출·분류 계측 |
| [실제 큐·신선도](sce_queue_freshness.png) | 격리 연구 계산이 포함된 2fps 게시와 8면 신선도 |
| [Local 지원 감사](sce_support_categories.png) | 설정 32개에서 지원·개발·가시성과 소유 위험 분류 |
