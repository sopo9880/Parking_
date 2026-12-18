# MJA01 | 같은 정수 이동이 네 구역에서 관측되는가
[계획](PROTOCOL_ko.md) · [결과](../reports/micro-alignment/README.md). 로컬 사진 2장을 검사하려면 `python -B parking_reality_view/micro_alignment/inspect_pair.py first.jpg second.jpg`. 고해상도 원본을 640폭으로 표준화하며, 같은 파일이나 구역 불일치에서는 보류한다. 내부 수치 기준이지 현장 카메라 자세·움직임 인증이 아니다. 원본을 쓰거나 보내지 않는다. 연구 재현은 기존 로컬 공개 자료와 study.py, 공개 검산은 verify.py. NumPy·OpenCV·FFmpeg.

