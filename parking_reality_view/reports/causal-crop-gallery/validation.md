# 재현과 한계
Lin, Lockyer 및 Starwit Technologies GmbH의 [RoundaboutHD 공식 자료](https://researchdata.bath.ac.uk/1574/). 파일명의 프레임을 15fps 시계로 사용했다. [CTX01](../crop-track-crosswalk/README.md)에서 발견한 다른 표의 ID 체계와는 결합하지 않았다. 213개 평가 차량의 실제 공개 사진 794장을 사용했다. 카메라 내에서 같은 차인지를 아는 이상적 추적을 가정해 차량·카메라별 최초 사진 571장을 질의로 삼았고, 상대 카메라에서는 해당 시점보다 엄격히 이전인 최근 사진을 차량별 하나만 남겼다. 카메라 간 공통 주석 신원은 정답 계산 때만 썼다. 같은 프레임 사진과 미래 사진으로 비어 있는 후보를 채우지 않았다.
 
기존 로컬 [ResNet18 비교](../coarse-embedding-transfer/README.md)와 같은 중앙 32×24 색 입력·고정 가중치·2스레드 CPU를 사용했다. 기존 571개 대표 벡터와 이번 별도 추출 벡터의 코사인 모두 0.999999 초과. 원본 사진은 메모리에서만 처리하며 사진·주석번호·개별 시간·벡터·가중치는 배포하지 않는다. 예측 후보를 봉인하고 시각별로 원 관측 목록에서 다시 최근 노출을 열거해 전체 후보 집합과 분모를 대조했다. 90초의 서로 다른 선택지는 총 35,244쌍. 동일 source/target에 대한 반복으로 오차를 독립 새 현장의 확률로 제시하지 않는다. 
   
자료 캐시에서 `python -B parking_reality_view/causal_crop_gallery/run.py prepare`, `freeze`, `score` 순서. 저장소만 있으면 `python -B parking_reality_view/causal_crop_gallery/verify.py`로 12방향×5시간창×3기법 합산, 미래/과거/없음 구분, 9개 단위시험과 200프레임 합성 시연을 검산한다. 실제 연속 CCTV에서 카메라별 단일 추적이 틀리거나 방문했지만 대표 사진이 없을 수 있다.
