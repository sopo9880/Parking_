# EPS01 재현
[사전계획](PROTOCOL_ko.md)과 [결과·시연](../reports/edge-profile-shift/README.md). 기존 공개 소스/차량 마스크를 원자료 관리 범위 내 보유한 경우 freeze.py → score.py. 저장소에서는 `python -B parking_reality_view/edge_profile_shift/verify.py`로 계산·영상·해시를 검증한다. Python, NumPy, OpenCV, Pillow, ffmpeg/ffprobe. 원본·스케치·가중치는 전송하지 않는다. 파일 크기는 두 축의 UInt8 필드만이며 통신 헤더·메타데이터는 제외한다.

