# DHM01 재현

[결과](../reports/density-head/README.md) · [사전등록](PROTOCOL_ko.md) · [H 기록 및 자료 준비](../vehicle_masks/README.md) · [점유 대수 누락을 발견한 APX01](../reports/bay-anchor/README.md).

1. 공개 MetaPKLot 사진/차량 주석, VM01과 브리지의 고정 H 검출, DS01의 로컬 ImageNet ResNet18 가중치를 준비한다. GPU 환경의 PyTorch·torchvision, OpenCV, NumPy 필요. `python -B parking_reality_view/density_head/fit_predict.py`: 지정한 학습 카메라 차량 주석으로만 적합한다. 평가 카메라의 메타데이터에서 이미지 목록만 읽고, 해당 차량 주석은 채점 전까지 사용하지 않는다. 새로운 모델 설치나 외부 API 없음.
2. 비공개 기록은 DHM01_STORE(기본 로컬 앱 캐시)에만 저장한다. `python -B parking_reality_view/density_head/score_density.py`: 먼저 봉인 확인 후 새 카메라 주석을 연다. 데이터 파일과 가중치의 지문을 요구하므로 공개 브랜치만으로 원본 실험 재실행은 불가능하다. 다른 PC의 수치가 비트 단위 재현되는지는 검증하지 않았다.
3. `python -B parking_reality_view/density_head/verify.py`는 제출된 익명 집계로 기준·분모를 재계산한다. Python, NumPy, ffmpeg/ffprobe 필요. `demo.py`는 Pillow로 합성 시연만 렌더한다. 개별 사진, 실제 차량 위치, 계수는 포함하지 않는다.
