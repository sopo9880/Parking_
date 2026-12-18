# 검증 기록
출발 d809779, 사전등록 a541c2f. [MetaPKLot](https://github.com/DSBD-Research/MetaPKLot-Dataset)의 브라질 세 주차장 자료. UFPR05에만 학습 주석을 썼고 다른 두 주차장의 채점 주석은 새 판독이 봉인된 뒤 열었다. 기존 후기 사진의 선행 연구 결과는 이미 알려져 있기에 완전 맹검 주장이 아니다. 64장의 신규 사진은 EPR01의 시설별 256장과 ID가 겹치지 않으며 실제 입력한 학습/기존/신규 사진 간 바이트 SHA 중복도 없었다.

봉인 d889230f731ec8b07834b26c843db05cade692c5a9a40add09eaab4dec7bace6. 새·기존 327장 16,099개 자동 위치, 48,297개 방법 판정. 별도 최소제곱/SVD로 가중 ridge를 다시 풀고 예측과 주차면 최적 대응을 검산했다. 불일치 0. 네 개 시설×시기 조합(두 시설, 기존·신규)에서 각 한 장씩 원본을 다시 추론, 정위치·반사위치 특징 762개 수치 최대 절댓값 차 0. 단위시험 8개. 구역 밖·미대응을 정답으로 삼지 않았다. 원본, 앵커, 학습한 계수, 가중치는 배포하지 않는다. 실제 세 CCTV/Jetson에서 실행한 결과가 아니다.

재현: 독립 검증은 python -B parking_reality_view/independent_crop/verify.py (SHA·시험·도식 200프레임 전체 디코드). 원본 환경은 freeze.py → score.py → audit.py → replay.py 순서.
