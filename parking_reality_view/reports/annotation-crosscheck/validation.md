# 재현 및 독립 검산
EVC01 26790ab 기반, 사전계획 25d3c67. 후기 사진 24장씩 선택 SHA-256 d0c42e26abb71b4609f784cb51d2ff3fdacf4950544a72cdf032fb2b5f0b0d85. 원본 자료 전체 대신 무료 공개 미러에서 필요한 JPEG·XML만 요청했다. 전송 바이트 17,436,318. PUCPR 표본 2개는 두 파일 모두를 유효하게 받지 못해 제외(HTTP 오류와 형식 부적합); 대체 사진을 쓰지 않았다. 서로 다른 사진을 같은 시점이라고 추정한 경우는 없다. 나머지 46쌍은 비교 JPEG의 바이트까지 일치했다.
- 전체 체크아웃에서 선행 EVC01 캐시와 MetaPKLot 공개 입력을 준비한 뒤 python -B parking_reality_view/annotation_crosscheck/pull_public.py → score.py → audit.py. 외부에 원본 사진을 업로드하는 과정은 없고 공개된 경로만 요청한다. 나중에 미러가 누락된 파일을 제공하면 사용 가능 표본 수, 수신 봉인, 집계가 달라질 수 있다. 이 보고서는 results.json의 수신 지문을 기준으로 했다.
- XML의 contour 내부 point와 Point를 모두 허용하고 점유 속성이 비어 있으면 미확인이다. 독립 검산은 동일 JPEG를 다시 비교하고, OpenCV 모멘트로 두 주석의 다각형 중심·넓이를 별도 계산했다. 스칼라 거리와 최대 이분 매칭 크기를 확인했다. 46장·공통 위치-사진 2,872건 및 빈자리 제안 재분류가 일치했다. 이 검증은 어느 주석도 실측 현장 진실로 승격하지 않는다.
- 공개 파일만 검증: python -B parking_reality_view/annotation_crosscheck/verify.py (8단위시험, 표 합계 및 SHA, 200프레임 합성 영상 완전 디코딩). 사진·XML·개별 위치는 커밋에 없다.
