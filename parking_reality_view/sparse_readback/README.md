# RBK01 자료와 재현 절차
[결과](../reports/sparse-readback/README.md) · [기준](PROTOCOL_ko.md) · [자료·주석 정의](../reports/vehicle-masks/validation.md) · [설치본 함수와 같은 계열의 Ultralytics ops](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/ops.py). 실제 시험 버전은 8.4.191로 고정했다. 라이브러리 자체에 이미 마스크 보간 메모리 제한이 있고, 본 연구는 개별 ROI 복사와 한정 개수별 결과 반환을 비교한다.
- VM01의 공개 원본·검증된 가중치 및 CUDA PyTorch 2.11.0+cu128가 있는 PC에서 연구 디렉터리 `python -B infer.py`. 실제 비식별 공개 이미지의 전방 출력은 메모리에서만 처리한다. 연구용 마스크와 개별 시간은 RBK01_STORE(개인 PC 폴더)에만 기록한다.
- 전체 봉인 생성 뒤 기존 공개 Y 아카이브·주석을 준비해 `python -B score.py`. CPU 측량 시 NumPy, SciPy, pycocotools, OpenCV를 사용한다. 원본 클래스별 결과가 아닌 통합 차량 마스크 정확도다.
- 공개 파일만 검사: 저장소 루트에서 `python -B parking_reality_view/sparse_readback/verify.py`. Python·NumPy·ffmpeg·ffprobe 이용. 마스크 일치 수·바이트·백분위 집계·해시·합성 영상 디코드를 확인한다. 원자료를 게시하지 않았으므로 공개 검증이 원본 GPU 실행의 독립 반복 실측은 아니다. 시연은 PIL 사용. 모델·원본 사진·개인 영상·좌표·토큰은 포함하지 않았다.

