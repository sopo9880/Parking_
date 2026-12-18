# MR01 재현
기준 OM01. Python 3.12, NumPy/OpenCV, 기존 동결 VM01 공개 패킷과 명부. [OM01 재현](../observation_map/README.md)의 경로 변수 사용. MR01_STORE는 선택적 로컬 캐시. 원본 사진이나 주석을 열지 않는다.
1. python -B parking_reality_view/map_refresh/test_mr.py
2. 같은 폴더 prepare.py로 공용 H 지문과 CNR 상태열을 고정한다. 기존 바이트가 다르면 중단.
3. evaluate.py → summarize.py 순으로 독립 패킷 대조·카메라 재표집. 공개 결과에는 카메라별 합계와 시간 간격 분포만 남김.
4. demo.py (Pillow/FFmpeg), verify.py로 실행. 배포 재검증은 비공개 캐시 없이 가능.
목표는 송수신 지도 일치이며 위치 인식 성능이 아니다. 수치와 제약은 [보고서](../reports/map-refresh/README.md).
