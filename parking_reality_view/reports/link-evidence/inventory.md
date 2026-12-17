# LE01 · 연구 자산과 적용 범위

[이전 자산표](../reveal-detector/inventory.md)와 [SR01 최종 검증](../reveal-detector/validation.md)을 먼저 대조했다. 전체 대수가 주 목표를 가리지 않게 한다.

|분야|이어받은 자산|여전히 알 수 없는 것|
|:--|:--|:--|
|1 인식·형태|[단일 차량 검출 I](../parking-detector/README.md), [인접 윤곽](../vehicle-masks/README.md)|검출이 없는 위치의 실제 가시성|
|2 추적|[SR01](../reveal-detector/README.md)의 고정 두 시점 기본 검출과 공개 차량 ID|같은 위치의 차량이 바뀌었는지, 연결 실패 지점|
|3 존재 기억|[시간 유지 비교](../persistence-audit/README.md)|빈 검출이 소실인지 관측 실패인지|
|4 행동|[직접 관찰](../parking-direct-observation/README.md)|분 단위 사진 사이의 경로, 시설 출입|
|5 구조|[통행 경로](../study83/report.md)|자동 통행로가 모든 차로를 포괄하는지|
|6 공간|[화면 좌표](../study85/report.md)|세계 좌표와 실제 거리|
|7 카메라 관계|[공통 화면 단서](../crossview-evidence/README.md)|시차·중복 판정의 현장 일반화|
|8 재식별|[대응 한계](../assignment-bounds/README.md)|다른 화면의 동일 차량|
|9 통합 상태|[기억 일치도](../consensus-memory/README.md)|시설 전체의 고유 차량 수|
|10 실행|[이전 처리 시간](../reveal-detector/runtime.json)|새 연구의 배포 지연과 Jetson 성능|

**이번 대상은 1·2·3이다.** SR01 후속에서 같은 위치의 교체 경보가 틀린 215건 중 206건이 동일 주석 ID와 겹쳤다. 이는 이미 기하학적으로 연결한 곳의 결과다. 반대로 짝을 찾지 못한 곳에서는 합성 대조에서만 335건의 거짓 변화가 보였다. 두 수를 더하거나 실제 사진 쌍의 원인으로 옮기지 않는다. 실제 사진에서의 기회와 실패를 먼저 분리한다. 운영 추론에 수동 주차면·카메라 대응표·시작 대수·정답 ID를 추가하지 않는다. 현대 개발 영상은 새 현장 시험이 아니다.
