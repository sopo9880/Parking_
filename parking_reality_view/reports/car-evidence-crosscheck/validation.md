# ICW01 검증 및 재현

고정 입력: EVC01 봉인 178561f1a126e92b4d088479c510515abe2e46c40fa43d458d791c080a678f7c. 두 시설의 원본 공개 차량 아카이브는 results.json의 car_sha와 일치한다. 연구 코드가 고정 SHA를 확인한다. 사전등록 8d5ffb4. 각 시설 256장의 날짜를 달력순으로 비교하며, 판정 당일의 다른 프레임과 미래 프레임은 선행 근거에서 제외한다.

1. 기존 공개 MetaPKLot 재현 자료와 EVC01 봉인을 갖춘 로컬에서 `python -B parking_reality_view/car_evidence_crosscheck/score.py`, 이어서 `audit.py`를 동일 경로에서 실행한다(단, 코드 자체를 절대 또는 저장소 내 경로로 지정). 이 단계는 원본 영상 또는 현장 데이터를 요구하지 않는다.
2. 주 경로는 NumPy 교집합 배열·OpenCV 다각형 검사·이분 탐색, 독립 경로는 스칼라 IoU·광선 교차법·날짜 집합을 사용했다. 주차면 대응도 10px 격자 변환과 독립 원래 픽셀 계산을 비교했다. 차량 앵커×사진 66,048조합에서 도출된 시설별 분모·주차면 분류·단일 차량 지지·반복 이력의 최종 집계 불일치 0. 개별 사진의 판정이 전부 같다는 포괄적 주장은 하지 않는다.
3. 공개 복제본에서 `python -B parking_reality_view/car_evidence_crosscheck/verify.py`. 데이터 없이 단위시험 8건, 결과·시연 SHA-256, MP4 200프레임 전체 디코드 및 주요 집계가 재현된다. 전체 연구 수치 재계산에는 위 공개 벤치마크의 기존 로컬 파일이 필요하다. Python·NumPy·OpenCV·FFmpeg 필요; 연구 집계에는 SciPy 추가.

