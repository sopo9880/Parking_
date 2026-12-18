# SGH01 재현

[보고서](../reports/stale-grid-hold/README.md) · [사전등록](PROTOCOL_ko.md) · [FRZ01 개발/평가 기록](../frame_freshness/README.md) · [VM01 로컬 가중치](../vehicle_masks/README.md).

1. FRZ01의 봉인된 개발 결과/블록별 점수와 공개 EPFL 원본 압축 두 개, 기존 YOLO26m-seg를 준비한다. 해당 GPU Python에서 `python -B parking_reality_view/stale_grid_hold/run_hold.py`로 영상별 관측·유보 기록을 만든다. 실제 RTSP 또는 사설 CCTV를 열지는 않는다. SGH01_STORE는 작업트리 바깥 개인 캐시다.
2. `python -B parking_reality_view/stale_grid_hold/score_hold.py`에서 주석을 개봉해 최신 입력 vs 지연 입력을 동등하게 대조하고 공개 집계를 만든다. 개인 캐시가 없으면 사진별 재현/감사가 불가능하지만 제출된 분모와 기준은 별도 검산 가능하다.
3. `python -B parking_reality_view/stale_grid_hold/verify.py`는 공개 집계·6개 단위시험·SHA·전체 시연 복호화를 확인한다(Python, NumPy/OpenCV, ffmpeg·ffprobe). `demo.py`는 Pillow로 가상 격자만 그린다.
