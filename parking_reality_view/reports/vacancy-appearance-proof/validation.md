# 재현·검산
사전계획 f80cc08, PBO01 c585b10 기반. 원본 4,073장 날짜·시각·카메라번호별 SHA 묶음 4979c501e6bc7a9ded5d74edb166ed51b86d1306ec2b3714a46aae06d8cda9bc. 정답을 열기 전 봉인 SHA-256 932b1eab1b5a9e2e8e5ec612de2d097c47bc803825fe71d26f5de6fa2233765a.
- 전체 체크아웃에서 이전 PBO01의 모델과 증적이 있으면 python -B parking_reality_view/vacancy_appearance_proof/freeze.py → score.py → audit_visual.py. 공개 원본 위치는 clock_geometry/parking_detect.py와 동일. 실제 사진·위치·템플릿·개별 판정을 배포하지 않는다.
- 독립 구현은 실제 원본에서 학습 패치 52,121건과 보조 시각의 패치 979건을 다시 추출하고, 위치 연결 및 공식 패치 연결, 상태별로 두 번째로 작은 날짜 거리와 보류 판단을 다시 계산했다. 883건의 제안·적격 조건과 집계가 모두 일치했다. 같은 OpenCV 리사이저를 공유한다. 정수 보간은 밝기 이동에 완전 불변하지 않다.
- 공개 파일만 있으면 python -B parking_reality_view/vacancy_appearance_proof/verify.py. 합성 단위시험 8개, 결과 합계 및 SHA, 200프레임 영상 전체 디코딩.
