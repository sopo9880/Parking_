# VST01 검산

사전등록 8d5af4c. EVC01 공개 평가 263장 및 원래 15일 프로필을 재사용했다. 소스: [UFPR PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/) 및 선행 연구의 MetaPKLot 차량/주차면 주석. 실험에서 공개 사진을 실제로 재추론했지만 이식된 차량은 **합성 개입**이다. 사진을 보내거나 비공개 장면을 사용하지 않았다. 실제 동시 3-CCTV, 차량 행동/신원, Jetson 측정 아님.

- 동일 앵커와 이미지 중복 없음. 수신·차량 공여·바닥 공여 날짜가 서로 다르며 공여는 항상 이전 날짜. 주석 실루엣 영역에서 수신 및 바닥 공여의 다른 차량 주석 합집합은 1% 이내. 선택 봉인 48c4ac0decf0d120602a8a5550bf368f7ee421fc07f6ccb3cec8e9a388e3e815.
- 독립 검산은 전체 화면에서 실루엣을 다시 그려 이미지별 SHA, 바뀐 픽셀 수, 마스크 밖 픽셀 완전 일치, 별도 IoU 계산과 Hungarian 배정, 무늬 거리 두 개로 공석 판정을 재구성했다. 마스크 면적 합 72,294픽셀, 이미지 93장 85,708,800픽셀 위치. 차이 0. 모든 추론 상자와 원본은 PC에만 보관했다. 모델 자체가 진실임을 재검증했다는 의미가 아니다.
- 소스 재현(PC 기존 데이터·모델·GPU 환경): 코드 디렉터리의 select_cases.py → experiment.py → tally.py → audit.py → demo.py. pretrained SHA·이미지 SHA는 고정된 선행 파이프라인이 검사한다. 공개 복제본에서 `python -B parking_reality_view/vacancy_silhouette_transfer/verify.py`는 기존 개별자료 없이 합성 단위시험 8개, 주요 집계·모든 보고 자료 SHA 및 200프레임 전체 디코드를 검증한다.

