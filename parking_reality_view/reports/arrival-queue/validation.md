# 검산과 한계
사전등록 2ad2698 → 구현 고정 655ecfc → 독립 점검 코드 8dccfb9. [EPFL 공개 사진](https://documents.epfl.ch/groups/d/di/disal-sem/public/multiclass_ground_truth_images.zip)과 [공개 주석](https://documents.epfl.ch/groups/d/di/disal-sem/public/multiclass_ground_truth.zip)의 원본 지문 및 모델·코드 지문은 seal.json에 남겼다. 80개 묶음 시점 중 세 카메라의 차량 주석 파일이 모두 있는 시점은 46개다. 누락 주석은 빈 주차장으로 보지 않았다.

압축 사진을 메모리에 읽고 3회 준비 추론 뒤 디코드·GPU 검출·셀 지도 생성 및 완료까지 단조 시계로 쟀다. 각 카메라에 5/35Hz, 위상 차와 계획한 지연을 주고 각 방식·속도·묶음당 2회 시행했다. 4틱 준비 뒤 36회 조사했다. 보고하려면 각 카메라 결과가 2틱 이내이고 세 결과의 촬영 순번 최대 차이가 1틱 이하여야 한다. 지연 분포는 **처리가 끝난 입력**에 한정한다. 지연을 줄이려고 버린 프레임은 별도로 집계했다.

별도 코드가 서비스 순서 3,079건, 조사 시점 1,152건, 지연 p95 8건을 재계산했다. 240장의 반복 결과에서 상자·격자 지문 불일치는 없었다. A의 여섯 판정은 높은 부하에서 F보다 보고범위 증가 O, 낮은 부하 범위 유지 O, 높은 부하 완료 p95 감소 O, 개별 카메라 50% 이상 X, Q 대비 5%p 향상 X, 반복 검출 지문 일치 O다. 35Hz 방식별 조건부 셀 오차는 표본이 달라 직접 비교하지 않았다.

공개 패키지는 카메라별 원본 사진, 촬영 시각, 식별 정보, 모델 가중치나 실제 박스를 포함하지 않는다. measurements.json의 완료 지연은 시간순·카메라 연결 없이 정렬한 값이다. `python -B parking_reality_view/arrival_queue/verify.py`로 집계, 입력 보존, 독립 단위 시험, 240프레임 합성 영상 전체 디코드 및 SHA를 확인할 수 있다. [집계 측정](measurements.json) · [판정](summary.json).
