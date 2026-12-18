# TB01 실행
[결과](../reports/triple-batch/README.md) · [프로토콜](PROTOCOL_ko.md) · [입력 출처·이용 조건](../reports/vehicle-masks/validation.md) · [모델 구현](https://github.com/ultralytics/ultralytics).
- 공개 픽셀/고정된 VM01 입력 아카이브와 정상 라이선스의 기존 YOLO26m-seg 가중치를 로컬에 준비한다. CUDA 환경에서 연구 폴더의 `python -B infer.py`. 90장×두 가지 세트 구성으로 투입한다. 데이터로더가 실제 사용한 AutoBackend의 NCHW는 forward 훅에서 얻고 최대 메모리는 매 측정 전 재설정한다. TB01_STORE에만 개인 추론과 실측 기록을 둔다.
- 예측·시간 봉인 후 로컬 주석과 NumPy/SciPy/pycocotools/OpenCV로 `python -B score.py`와 `python -B subgroups.py`. 검출 후보는 공통 차량 차종이며, 연구 목적은 클래스별 분류나 재식별이 아니다.
- 저장소 루트에서 `python -B parking_reality_view/triple_batch/verify.py`: ffmpeg·ffprobe 사용, 공개 합계/백분위 범위·합성 테스트·해시와 영상 확인. 이 단계에서 원본이나 가중치를 가져오지 않는다. 공개 파일만으로 측정치를 다시 조합할 수 있지만 실제 장치 추론 속도 재현은 같은 입력·라이브러리·하드웨어가 필요하다. 시연은 PIL로 그린 가상 장면이다.

