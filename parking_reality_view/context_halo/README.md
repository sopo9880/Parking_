# CH01 재현
[실험과 수치](../reports/context-halo/README.md) · [규약](PROTOCOL_ko.md) · [NR01 기반](../reports/native-resolution/README.md) · [공개 입력과 주석 정의](../reports/vehicle-masks/validation.md).
- 완전 재실행은 로컬의 동일한 VM01 공개 이미지, 미리 보유한 YOLO26m-seg 모델·주석, NR01 봉인이 필요하다. 자료의 이용 조건에 따라 별도로 준비한다. 외부 모델/API 호출, 원본 외부 게시, 차량 ID/주차면 입력은 없다. 기존 CUDA PyTorch 2.11.0+cu128·Ultralytics 8.4.191에서 연구 폴더의 `python -B infer.py` 실행. 개인 출력 경로는 CH01_STORE(기본은 PC 로컬 연구 캐시).
- 전체 예측 봉인 생성 후에만 NumPy/OpenCV/SciPy/pycocotools 환경으로 `python -B score.py`. 전체화면 H는 VM01, 좁은 비교 N은 NR01 보존 결과를 사용한다. COCO 검산은 최고 겹침 쌍의 원본 크기 마스크/박스를 별개로 계산한다.
- 원본 없는 검산: 저장소 루트에서 `python -B parking_reality_view/context_halo/verify.py`(Python·NumPy·OpenCV·ffprobe·ffmpeg). 점검은 집계·공개 자료 무결성과 시연 영상 재생이며 비공개 패킷이 없는 환경에서 GPU 실험을 다시 했다는 뜻은 아니다. `demo.py`는 합성 사각형만 그린다.

