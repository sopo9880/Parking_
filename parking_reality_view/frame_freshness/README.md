# FRZ01 로컬 재현

[판정](../reports/frame-freshness/README.md) · [사전 규약](PROTOCOL_ko.md) · [선행 EPFL 자료 출처/지문](../temporal_overlap/datasets.py).

1. 기존 공개 EPFL 순차 이미지 압축본을 FRZ01_INPUT에 지정하거나 이전 표준 경로를 사용한다. 연구는 자동 다운로드·CCTV 접속·영상 외부 전송을 하지 않는다. `python -B parking_reality_view/frame_freshness/records.py --fit` 후 `--evaluate`로 실행. FRZ01_STORE에 개별 점수와 개발 결과를 보존한다.
2. `python -B parking_reality_view/frame_freshness/grade.py`에서 기록 해시, 지연, 정상/복구 오경보, 입력 신선도 식별 한계를 별도 검산. `demo.py`는 Pillow/ffmpeg를 사용하여 인공 도식만 만든다.
3. 원본 없이 제출물을 검사하려면 `python -B parking_reality_view/frame_freshness/verify.py` (NumPy·OpenCV, ffmpeg·ffprobe). 신규 현장에서 경보 문턱이 유지되거나 취득 순번을 신뢰할 수 있다는 보장은 없다.
