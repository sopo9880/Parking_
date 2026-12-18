# QRC01 | 국소 대수 오차 범위
[사전 계획](PROTOCOL_ko.md) · [결과](../reports/local-residual-bands/README.md)
기존 공개 보정·검출기 저장 자료 접근 권한이 있는 로컬에서 freeze.py → score.py → demo.py 순으로 실행한다. 공개 검산: python -B parking_reality_view/local_residual_bands/verify.py (NumPy, FFmpeg). 시연 생성에는 Pillow가 추가로 필요하다. 기존 연구의 count_bands 자료 읽기 코드를 재사용하며 새 검출/모델 다운로드는 없다.
