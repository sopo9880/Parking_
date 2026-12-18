# FB01 재현
Python 3.12, NumPy, OpenCV, SciPy, pycocotools, FFmpeg. BS01과 같은 VM01 공개 패킷/명부 외에 VM01의 기존 CNR·NDIS·PKLot 공개 주석 경로를 사용한다. 이전 VM01의 VM01_STORE, VM01_INPUTS, VM01_META, VM01_NDIS 설정 안내를 참고한다. FB01_STORE를 개인 캐시 폴더로 지정하면 된다. 실행기는 기존 다른 바이트를 덮어쓰지 않는다. 경로 권한과 저장 공간을 먼저 확인한다.
```
python -B parking_reality_view/frame_budget/test_fb.py
python -B parking_reality_view/frame_budget/pack_scene.py dev
python -B parking_reality_view/frame_budget/pack_scene.py held
python -B parking_reality_view/frame_budget/score.py dev
python -B parking_reality_view/frame_budget/score.py held
python -B parking_reality_view/frame_budget/summarize.py
python -B parking_reality_view/frame_budget/demo.py
python -B parking_reality_view/frame_budget/check_bundle.py
```
예측 고정과 정확도 평가를 분리한다. 정답 파일을 열기 전에 고정한 예측 지문과 일치해야 한다. 단위시험 및 마지막 검증기는 원자료 없이 실행 가능. [사전 규약](PROTOCOL_ko.md) · [결과 및 시연](../reports/frame-budget/README.md).
