# 출처·재현·제한

기준 7320bcb, 사전등록 6d3fa5c. EPFL Multiclass의 [공개 자료 배포처](https://documents.epfl.ch/groups/d/di/disal-sem/public/)에서 기존 승인된 로컬 사진·주석을 재사용했다. 6카메라 × 242개 비연속 샘플, 개발/평가 121개씩. 연속 프레임의 속도·개별 차량 신원이나 장치 실시간 효과를 검증하지 않았다.

freeze_thq.py는 실제 공개 JPEG 1,452장을 읽어 카메라별 배경과 미리보기를 계산한다. 정답·시험 전체화면 검출을 읽지 않고 시간표를 봉인(dd7781181886deb4239b596baf5b0746faea807affe6b75bbccfd9ae949b45d9). score_thq.py가 기존 전체화면 960px YOLOv8m 출력(동결 SHA 5cb76e4966e0568cf2a08e4a01a12cc5d569b409bfcb97b2f296ca566fa74140) 및 공식 차량 박스와 일대일 매칭. 절차가 참 차량 분류까지 보증한다는 뜻은 아니다.

별도 audit_thq.py는 영상 누적 정렬, 정수 비교 및 증대경로 최대매칭으로 재계산: 개발 경계 포함 1,464개 순위 성분, 726개 정답/검출 화면, 원격 결과의 1,210개 선택(4방법과 사후 최선), 불일치 0. 공개 검증: python -B parking_reality_view/thumbnail_quota/verify.py. 원자료 캐시 환경은 freeze_thq.py → score_thq.py → audit_thq.py. 8개 기초검사, 해시 및 합성 시연 200프레임 검수. 시연은 촬영 원본이 아니며 차량/사람·시간별 위치는 게시하지 않는다.
