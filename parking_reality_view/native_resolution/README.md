# NR01 reproducibility
측정: 공개 NDISPark 및 CNRPark-EXT/MetaPKLot로 진행했다. [VM01 자료·주석 정의](../reports/vehicle-masks/validation.md), [고정 공개 지문](../reports/vehicle-masks/public-fingerprints.json), [CNRPark](https://cnrpark.it/), [Ultralytics 구현](https://github.com/ultralytics/ultralytics).
- 예측: 공개 데이터 원본과 VM01의 기존 정확한 공개 입력 지문·YOLO26m-seg 가중치를 적법하게 로컬 준비한다. 표준 VM01 디폴트 경로나 VM01_INPUTS/VM01_Y 등을 사용한다. 오프라인 CUDA PyTorch 2.11.0+cu128, Ultralytics 8.4.191. 연구 디렉터리에서 `python -B infer.py` (재개용 로컬 파일은 NR01_STORE). 레이블을 읽지 않는다. 디스크 출력에는 사진별 예측이 있으므로 공개하지 않는다.
- 채점: VM01의 주석과 공개 예측 캐시가 있는 로컬 환경에서 NumPy/OpenCV/SciPy/pycocotools를 사용해 `python -B score.py`, `python -B audit.py`. 예측 봉인이 맞지 않으면 채점하지 않는다. 추론과 로컬 시간은 하드웨어·버전에 종속된다.
- 공개 단독 검증: NumPy/OpenCV, ffmpeg/ffprobe가 있는 환경에서 `python -B parking_reality_view/native_resolution/verify.py`. 결과의 집계 수식·구간·테스트·공개 파일 SHA·시연 디코드를 확인한다. 원본 미포함 상태라 GPU 추론 자체 재실행은 아니다.
- `demo.py`는 PIL과 FFmpeg로 합성 기하만 그린다. 공개 공개물의 개인 캐시, 원본 이미지, 프레임별 위치, 가중치는 없다. 기존 연구와 운영 main은 수정하지 않았다.

