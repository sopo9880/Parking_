# ZWC01 재현

[결과](../reports/zoom-witness-cap/README.md) · [사전 규약](PROTOCOL_ko.md) · [밀도 가중치 준비](../density_head/README.md) · [VM01 자료·추론환경](../vehicle_masks/README.md).

1. DHM01의 동결 로컬 계수와 원래 ResNet18, VM01 고정 H·브리지·YOLO26m-seg, 공개 CNR/PKLot/NDIS 사진을 먼저 준비한다. 운영/비공개 CCTV는 쓰지 않는다. 같은 환경에서 `python -B parking_reality_view/zoom_witness_cap/observe.py`. 비용이 있는 서비스나 자동 다운로드 없이 관측만 생성. ZWC01_STORE를 기본 개인 캐시 이외의 별도 빈 폴더로 지정 가능.
2. 봉인 뒤 `python -B parking_reality_view/zoom_witness_cap/grade.py`: 원본 주석과 H 대조기, 9×16 격자 합과 매칭을 재계산. 공개에는 집계만 저장한다. 공개본을 검증하는 경우 원본을 덮어쓰지 않고 별도의 작업복사본을 쓴다.
3. 공개 제출물 검증: `python -B parking_reality_view/zoom_witness_cap/verify.py`(Python 3, NumPy/SciPy, ffmpeg/ffprobe). 실제 사진 없이 합성 도식만 다시 그리려면 `demo.py`(Pillow).
