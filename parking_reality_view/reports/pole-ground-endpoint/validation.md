# 재현 기록
출발 fd1a638, 사전계획 2c41fb6, 후보 봉인 83a768b5196490e9e83aa7c29505d6fd49e5df3e5f3fe982e6ac323ad17c311b. [원저자 SegNet/CamVid](https://github.com/alexgkendall/SegNet-Tutorial/tree/bb68b64e72cb004b3ed927fee0f5624dd8097498/CamVid) 233+101장. SPT01 고해상도 기둥 지도와 기존 ADE 지면 정보를 지문 확인하고 사용했다. 새로운 GPU 추론·훈련 없음. 운영 선택이 끝나기 전에는 기둥/지면 주석을 쓰지 않았다. 화면 끝이어서 아래쪽 42점이 없으면 제외했다.

독립 구현에서 SciPy 8연결, 화소 직접 조회로 후보와 세 대조를 재현하고 거리-최소 일대일 할당을 최대 이분 매칭으로 추가 검증했다. 334장, 자동 끝점 2,406개, 참조 끝점 3,135개, 6픽셀 이내 899개 대응. 집계 오류 0. 대응한 미확인은 정밀도 분모에서 별도 제외하고, 대응하지 못한 출력은 적중으로 세지 않았다. 연결 성분은 실제 고유 기둥 ID가 아니다. 검증 명령 python -B parking_reality_view/pole_ground_endpoint/verify.py (8개 시험, SHA, 합성 200프레임). 원본·마스크·개별 좌표·가중치 미게시.
