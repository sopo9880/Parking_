# FDP01 | 주차장 경로를 이용한 2초 변위 예측
[사전 계획](PROTOCOL_ko.md) · [연구 결과](../reports/flow-direction-prior/README.md). DLP 수치 주석·MS01의 서명된 관측/인과적 추적 캐시가 있는 로컬에서 freeze.py → score.py → demo.py 순서로 실행. 공개 자료만 검산하려면 python -B parking_reality_view/flow_direction_prior/verify.py (NumPy·SciPy·FFmpeg). 시연 생성은 Pillow 추가. 지도, 주차면, 개별 차량의 실제 표지·속도·진행 방향은 추론기의 입력이 아니다.
