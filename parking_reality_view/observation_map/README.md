# OM01 재현
Python 3.12, NumPy/OpenCV/SciPy/pycocotools, Pillow 및 FFmpeg. VM01의 공개 패킷과 원주석 경로는 [VM01 재현](../vehicle_masks/README.md), 균등 44바이트의 전송 방식은 [FB01](../frame_budget/README.md) 준용. 보호된 개별 기록은 OM01_STORE 환경 변수(기본 사용자 로컬 ParkingObservationMap20261218)에만 저장한다. 스냅숏이 기존 파일과 다르면 중단.
1. python -B parking_reality_view/observation_map/test_om.py
2. python -B parking_reality_view/observation_map/predict.py (사람 주석 미사용; 공개 1,818장 예측 3계열의 출처 지문 확인)
3. 예측을 고정한 뒤 score.py, summarize.py 차례로 실행. compare_high.py는 주 채점 뒤의 탐색 대조로 합격 판정에 미포함.
4. demo.py는 원본 대신 기하 도형만 사용. verify.py로 배포본의 JSON·해시, 영상 전체 디코딩과 단위시험을 검증. 검산기는 사람 주석·가중치 없이 동작한다.
5. Python 스크립트는 위와 같은 상대 경로에서 실행하면 된다. IOU/F1과 면적을 혼동하지 않도록 [보고서](../reports/observation-map/README.md) 참고.
