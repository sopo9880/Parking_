# PSC01 구현
결과·합성 시연은 [연구 보고](../reports/pointset-shift/README.md), 질문과 기준은 [사전등록](PROTOCOL_ko.md). 기본 Python·NumPy·SciPy·Pillow와 ffmpeg. 공개 검증은 `python -B parking_reality_view/pointset_shift/verify.py`. 원본·가중치 없어도 가능하다. 원자료를 가진 곳에서 freeze.py 후 score.py를 실행한다. 표결에 쓰이는 것은 두 시점의 무순서 중심 좌표뿐으로, ID는 운영 입력이 아니다. D 대조는 평가 자료 가공 때만 공개 궤적을 사용한다.

