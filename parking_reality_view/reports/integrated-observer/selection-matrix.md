# 10분야 자산 선별표
[전체 기계판독 표](selection-matrix.json). 기준 시점 Git 원격 233, 기존 로컬 236, 주간 181개 인덱스(181/181 원격 팁과 동일). 이름 합집합 242개: 양쪽 227, 로컬 전용 9, 원격 전용 6. 이번 브랜치는 제외. 242건은 고유 실험 수가 아니다.

각 행은 브랜치·커밋·주간 포함 여부·주 분야/관련 분야·문서 경로·해시·과거 매니페스트 대조 여부와 판정을 가진다. 분류는 브랜치명과 해당 커밋의 보고서 제목을 이용한 보수적 색인이고, 실제 사용 자산은 별도 수동 판정했다. 조건부는 실제 코드 기본값으로 켰다는 뜻이 아니다. 경로를 검증하지 못한 8건은 null로 남겼다. 161개 보고서의 원본 Git blob이 자체 매니페스트 값과 일치했고 나머지는 과거 매니페스트 검증으로 세지 않았다. reported_ratio_hint는 문서에서 자동 추출한 참고값으로 합격률이 아니다. 네 가지 실제 사용 항목과 나머지 보류의 이유를 구분했다.

|분야|주 색인 건수|이 버전에서의 선택·증거|남은 공백|
|---|---:|---|---|
|1. 차량 인식·형태|35|VM01 고정 Y 기준 검출·마스크만 채택. 이전 실행의 고정 Y 재현 669/669, 전체 분할 개선안은 채택하지 않음.|새 시설에서 실차별 마스크 정답|
|2. 단일 화면 추적|12|기존 study-aisle-count의 match 함수 재사용. 전체 카운트 규칙은 과거 자동 역사 증감 0/14·0/6으로 미채택. 새 추적기는 공개 이상 입력과 합성으로 별도 검증.|현장 IDF1·오결합·장기 가림|
|3. 존재 기억|12|관측과 짧은 기억을 분리하되 수량에는 미반영. CM01 위치 39/45 그대로여서 기억으로 대수 가산하지 않음.|실제 가림/퇴장 구분|
|4. 행동·상태|22|DSR01 정지틱 합의 98.07%였으나 사건은 1,165 대 506. 행동은 관측 프록시만 표시.|정차/주차/입출차 정답|
|5. 구조 발견|25|AT01 통과 흔적의 주차영역 오표시 48→15, 기준선 적중도 함께 감소. 영상에서는 알려지지 않은 지면 눈금 대신 영상평면 후보로만 연결.|실제 주차면·통행로 경계|
|6. 공간 표현|17|OM01 16×12 화면 격자 표현만 참조. 판정 규칙은 3/5로 미채택. 공간 셀이 비어도 빈자리라 하지 않음.|보정된 2.5D/3D·다중 뷰 정합|
|7. 다중 카메라 관계|10|SC01 21,360 질의·사전 5/5. 원래 E 동시 표시시각 선택 함수만 채택. 독립 촬영 시각으로 승격 금지.|각 카메라 절대 시계·시야 연결|
|8. 차량 재식별|18|AB01 오결합 위험. 실제 3화면 동일성 0/3 확인 상태 유지. 자동 중복 제거 미실행.|현장 간 동일 차량 쌍|
|9. 통합 상태|80|PVT01 오변경 84→91·실제 증감 15→14/31, TWW01 122→151·15→8/31. 둘 다 미채택.|시설 고유 수량·점유|
|10. 시스템 최적화|11|RBK01 사전 6/6, 2,292개 마스크 동등. 네 개씩 무손실 부분 읽기 채택. LMO01 294/294는 후보 중복판정이 필요할 때만 조건부.|실제 Jetson 전력/메모리·입력 지연|

## 직접 판단한 주요 자산
|자산·커밋|상태|증거/범위|
|---|---|---|
|[parking-aisle-count](https://github.com/sopo9880/Parking_/blob/71a472b1d9211b90f0ea0c93b1857a59ba99851c/parking_reality_view/reports/parking-aisle-count/README.md) (71a472b1)|adopt-component|Geometric match primitive only; automatic historical change 0/14 and 0/6, no count/event policy selected.|
|[parking-aisle-traces](https://github.com/sopo9880/Parking_/blob/cbbe716a4a977443ada4537fc2737a4214800396/parking_reality_view/reports/aisle-traces/README.md) (cbbe716a)|conditional|7 public clips: lane hits 8,482→7,447, bay intrusions 48→15. Metric T not transplanted to uncalibrated CCTV; through evidence only an experimental proxy.|
|[parking-assignment-bounds](https://github.com/sopo9880/Parking_/blob/35449b0c7028cbfa8df849a98643f29890f416b2/parking_reality_view/reports/assignment-bounds/README.md) (35449b0c)|disabled|Field cross-camera association unverified; no unique vehicle count or identity handoff.|
|[parking-consensus-memory](https://github.com/sopo9880/Parking_/blob/9da498db0b8324dc841d8c19dce885280f7bd2c8/parking_reality_view/reports/consensus-memory/README.md) (9da498db)|held|Count error 217→172, reviewed occupied locations 39/45 unchanged; do not add memory to count.|
|[parking-frame-freshness](https://github.com/sopo9880/Parking_/blob/66b6711e637d1064fcf651a415f7dc0867a9319e/parking_reality_view/reports/frame-freshness/README.md) (66b6711e)|conditional|250/300 frozen variants; below 90% criterion. Nominal source PTS is not physical freshness.|
|[parking-integrated-readback](https://github.com/sopo9880/Parking_/blob/dc3eb5b2f68e23aa99a452f35836e4e1130a1fe1/parking_reality_view/reports/integrated-readback/README.md) (dc3eb5b2)|conditional|2,700/2,700 identical outputs; aggregate median gain 14.95% fell below 20%.|
|parking-landmark-interval (9c59277e)|unpublished|Unfinished local LMI01; 8 untracked files. No result used.|
|[parking-local-mask-overlap](https://github.com/sopo9880/Parking_/blob/ed0a75a0347708a0ecb845b00d447c7be06f3b55/parking_reality_view/reports/local-mask-overlap/README.md) (ed0a75a0)|conditional|294/294 pairs matched; only needed with mask comparison; no duplicate pruning.|
|[parking-motion-association](https://github.com/sopo9880/Parking_/blob/0ce0608c568cb5d865eb13d1760ee67ba9bfec01/parking_reality_view/reports/parking-motion-association/README.md) (0ce0608c)|conditional|On three selected field cases wrong links 53→0, 34 valid preserved. No ground-truth coverage for all field identities.|
|[parking-observation-map](https://github.com/sopo9880/Parking_/blob/5648113d9433e62d0ad76797ada74934d81f0099/parking_reality_view/reports/observation-map/README.md) (5648113d)|conditional|3/5. Use image-grid representation only, not occupancy or a learned map rule.|
|[parking-patch-veto](https://github.com/sopo9880/Parking_/blob/685424fe50900aee71fbcba61a3a1c0c8f0a7d2f/parking_reality_view/reports/patch-veto/README.md) (685424fe)|rejected|Bottom-view false changes 84→91; genuine signed changes 15→14/31. No count veto.|
|[parking-snapshot-coherence](https://github.com/sopo9880/Parking_/blob/b4d1becf18465a10336e2704a3dcca44e8dc891e/parking_reality_view/reports/snapshot-coherence/README.md) (b4d1becf)|adopt-component|Exact common presentation stamp selector E only; 21,360 simulated queries; physical synchronization not established.|
|[parking-sparse-readback](https://github.com/sopo9880/Parking_/blob/f0c24af0c001cae9a39318e9191c3dbb4cdcfa21/parking_reality_view/reports/sparse-readback/README.md) (f0c24af0)|adopt-component|6/6; 2,292/2,292 bit-identical masks; only sparse readback, no count logic.|
|[parking-stop-reference](https://github.com/sopo9880/Parking_/blob/7c0edc42b8249ece20d56a09786b0cfb5d4483bc/parking_reality_view/reports/stop-reference/README.md) (7c0edc42)|conditional|2,210,427 public ticks, 98.07% stopped-tick agreement but 1,165 versus 506 events. Parking events not inferred.|
|[parking-time-replication](https://github.com/sopo9880/Parking_/blob/e2fa8c9d5351205c49907018bf6514c7a4e43064/parking_reality_view/reports/time-replication/README.md) (e2fa8c9d)|conditional|Public synthetic evidence: false approvals 76→0; 42/48 normal cases. No inference of site sync.|
|[parking-triwindow-witness](https://github.com/sopo9880/Parking_/blob/e305ef6f20c97f487bdfa148f38d8983c27129fc/parking_reality_view/reports/triwindow-witness/README.md) (e305ef6f)|rejected|False changes 122→151, signed hits 15→8/31. No count postprocessing.|
|[parking-vehicle-masks](https://github.com/sopo9880/Parking_/blob/2a7fbd0886b47111535a0e7b45ad7a727895420d/parking_reality_view/reports/vehicle-masks/README.md) (2a7fbd08)|adopt-baseline|Fixed Y baseline only: 669/669 Y masks reproduced in runtime subset. Enhanced masks improved adjacent pairs, not overall superiority.|

inventory-only 224건은 기본 엔진이 호출하지 않는 조사 자산으로 묶었다. 이 분류는 그 연구 전체가 실패했다는 판정이 아니다. 미게시 LMI01은 보존만 했다.
