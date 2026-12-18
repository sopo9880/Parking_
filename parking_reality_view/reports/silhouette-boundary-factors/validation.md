# SBF01 검산

사전등록 af917de. 전 연구의 고정 31쌍과 실제 추론 records를 SHA로 확인했다(계획 48c4ac0d…, 추론 dac3cc15…). 사람 주석은 편집 도형을 구성하는 데만 사용한다. 4조건×31쌍×2콘텐츠=248개 합성본 중 기존 H0 62개는 같은 SHA를 복원하고 검출기 재실행하지 않았다. 나머지 186개는 같은 모델·해상도·FP16·GPU에서 1회씩 실제 추론했다.

독립 계산은 SciPy 대신 정밀 OpenCV 거리 변환, 독립 채널 중위수 및 화소 연산, 스칼라 IoU 재배정, 2개 무늬 거리로 공석 여부를 복구했다. 재구성 248장의 개별 SHA가 일치했고, 228,556,800개 픽셀 위치를 포함한 합성본 검산, 시설별 160개 집계 수치 불일치 0. 가중치, 개별 상자, 원본이나 합성 공개 사진을 게시하지 않았다.

전체 재현: VST01 고정 자료가 있는 PC에서 코드 디렉터리의 run.py(GPU) → summarize.py → audit.py → demo.py. 공개 복제본 독립 검사: `python -B parking_reality_view/silhouette_boundary_factors/verify.py` (NumPy, SciPy, FFmpeg). 외부 사이트 원본은 [PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/), 주석은 선행 연구의 공개 MetaPKLot 자료. 합성 단위시험 8건 및 200프레임 전체 디코드 대상.

