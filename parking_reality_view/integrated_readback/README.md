# IRB01 재현

[결과](../reports/integrated-readback/README.md) · [사전 규약](PROTOCOL_ko.md) · [이전 모듈 단위 실험](../sparse_readback/README.md)

1. 기존 VM01 공개 입력과 동일한 로컬 YOLO26m-seg를 준비한다. [VM01](../vehicle_masks/README.md)의 설치/해시와 `data.py` 경로 변수 사용. 이 연구는 추가 다운로드나 외부 추론을 하지 않는다. 로컬 GPU Python으로 `python -B parking_reality_view/integrated_readback/bench.py`. 기록은 IRB01_STORE 또는 사용자 로컬 캐시에만 저장한다. 깨끗한 재실험에는 비어 있는 별도 IRB01_STORE를 사용한다(실측 시각은 달라짐).
2. 로컬 입력·이전 기록을 갖춘 Python에서 `python -B parking_reality_view/integrated_readback/score.py`. 데이터 해시와 결과, 36개 분위수, 두 유형의 동일 순번을 묶은 재표집을 검산한다. 제출된 결과를 보존하므로 새 측정 결과는 별도 작업 복사본에서 비교한다.
3. 집계 시연은 `python -B parking_reality_view/integrated_readback/demo.py`로 생성한다. 코드와 결과는 공개할 수 있는 요약뿐이다. 공개 파일 검증은 `python -B parking_reality_view/integrated_readback/verify.py` (ffmpeg·ffprobe, Python 3). 실제 CCTV나 Jetson은 사용하지 않았다.
