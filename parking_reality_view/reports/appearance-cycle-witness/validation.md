# 출처와 독립 검산
[RoundaboutHD](https://doi.org/10.15125/BATH-01574), Lin, Lockyer 및 Starwit Technologies GmbH, University of Bath Research Data Archive. [CEV01](../coarse-embedding-transfer/README.md)에서 실제 공개 크롭을 32×24로 줄여 추출한 봉인 순위만 사용했다. 별도 이미지 전송·모델 실행 없이 진행했다. 세 시야는 물리적으로 다르지만 시야별 오류는 독립이라는 가정을 하지 않았다.
 
카메라 네 대 중 서로 다른 세 대를 순서 있게 뽑은 24조합. 두 시야만 보는 기본 방법은 증인 후보 카메라 두 개 선택 때문에 동일 연결이 두 번씩 반복된다. 3,426개 질의 중 대상에 정답 있음 2,232, 대상과 증인 모두에 정답 있음 1,500. U로 남은 순서 없는 삼각형은 카메라 123/124/134/234 각각 2/3/0/2개. 모든 완전 삼각형이 출발·대상·증인 순서를 뒤집거나 회전해도 동일한 실제 세 크롭인지 전수 검산했다. 각 정책별 질의·정답·대상 부재·잘못된 후보·미응답 분해와 같은 응답량 비교를 교차 검산했다. 공개 집계에서 중복 제거된 올바른 방향쌍은 A 128, M 88, T 72, U 12, P 14다.
 
원본 주석/순위 캐시가 있는 PC에서 `python -B parking_reality_view/appearance_cycle_witness/run.py freeze` 다음 `score`. 공개 저장소에서 전체 순열·응답 수·개별 조건의 회전 대칭·8개 단위시험 및 200프레임 합성 시연 검산: `python -B parking_reality_view/appearance_cycle_witness/verify.py`. 개별 외형·후보·식별자, 가중치나 현장 영상은 포함하지 않는다.
