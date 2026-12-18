# 실험 자료·검산
[RoundaboutHD 공식 페이지](https://researchdata.bath.ac.uk/1574/) · [자료 DOI](https://doi.org/10.15125/BATH-01574). Yuqiang Lin, Sam Lockyer, Starwit Technologies GmbH, University of Bath Research Data Archive, 2025. 같은 연구 자료의 과거 시각·통로 특징 결과는 [APT01](../arrival-portal-rank/README.md). 공개 원자료의 주석 상자 수치만 로컬에서 사용했다. 코드가 수용한 실제 상자 범위와 지문은 봉인 파일 참조. 직접 측정한 물체 너비나 영상 외관이 아니다.
 
동일 카메라 안 주석 ID로 조각을 만드는 단계는 완전한 화면 내 추적을 가정한다. 똑같이 중복된 행을 합친 뒤 한 조각 안 같은 틱에서 상자가 서로 달랐던 4개 조각은 제거했다. 같은 ID가 다른 카메라에 있는지는 선택기가 알지 못한다. 0~195초 완료 조각에서 카메라별 52, 66, 72, 59개 샘플씩 진입/퇴장 기준 분포를 만들었다. 210초부터 이전 후보를 확보한 뒤 300~420초 도착만 점수화했다. 사람 설정, 외부 서비스, 원본 영상 전송 없음.
 
익명 순번별 모든 순위를 먼저 저장하고 지문과 규칙을 커밋했다. 채점에서 원 조각 전체를 다시 훑어 후보 집합을 검산하고, 정답의 역순위와 미리 정렬된 후보의 첫 일치 위치를 전체 대조했다. 같은 주석 ID 중 가장 늦게 퇴장한 다른 화면의 조각이 기준이며 여러 조각이 동시라면 어느 것이나 인정한다. 짝을 찾았다는 이유만으로 이동 경로를 증명하지 않는다. 독립 공개자료 캐시가 있는 컴퓨터에서는 `python -B parking_reality_view/handoff_relative_size/run.py freeze` 다음 `score`; 저장소만 있다면 `python -B parking_reality_view/handoff_relative_size/verify.py`로 네 그룹×다섯 방법의 순위 히스토그램/분모/기준·9개 시험·200프레임 합성 영상을 확인할 수 있다.
