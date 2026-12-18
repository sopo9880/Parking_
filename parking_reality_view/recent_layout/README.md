# RLM01 코드
[사전등록](PROTOCOL_ko.md) · [결과](../reports/recent-layout/README.md). 공개 복제에서는 `python -B parking_reality_view/recent_layout/verify.py`로 카메라별 집계·6개 시험·시연·SHA를 검산한다. Python, NumPy, SciPy와 ffmpeg/ffprobe가 필요하다. 연구 PC에서는 refresh_maps.py가 초기/중기 지도·선택을 먼저 봉인하고 후기 상태를 산출하며, score.py에서만 주석을 열어 별도 AO/AR 진단을 계산한다.
