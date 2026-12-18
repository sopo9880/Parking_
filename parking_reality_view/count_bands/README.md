# CBI01 코드
[사전등록](PROTOCOL_ko.md) · [결과](../reports/count-bands/README.md). 공개 검산: `python -B parking_reality_view/count_bands/verify.py` (Python 표준 라이브러리, ffmpeg/ffprobe). 연구 보관본이 있는 2E에서는 freeze_bands.py로 공개 보정량과 구간을 고정한 뒤 score.py로 개수만 검산. 검출 모델을 다시 실행하지 않고 원본 사진·주차면 위치를 읽지 않는다. 상세 현장 구간과 시점별 정답은 배포하지 않는다.
