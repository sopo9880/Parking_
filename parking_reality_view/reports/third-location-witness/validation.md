# 재현과 검산
GAT01 ec7c84e 기반, 방법 사전등록 e4ed957. 한 번에 실제 3개 카메라별 모델만 열고 대상 쌍의 보존 시간 링크 S·새 직접 아핀 A를 계산했다. 가장 작은 번호의 제3카메라를 선택한 주 분석은 직전 연구와 대상 후보가 같아야 한다(66, 양 끝 동일 43). 정답은 3대 모두 생긴 뒤 벌점까지 포함해 별도로 만났다.
- 전체 원격 체크아웃에서 선행 clock_geometry/three_trial.py의 공개 모델, parking_refs.py에서 검증하는 공개 CNR 참조 두 파일만 있으면 된다. 원본 개인 사이트는 필요 없다. Python·SciPy·NumPy. python -B parking_reality_view/third_location_witness/freeze.py 실행 후 score.py, audit.py 순. 개별 예측은 로컬 전용이며 SHA-256 c5e8ad7d56f85edb69cf2254cd3bbd6011a62dd7a5643bfce473b16bfd35a8c0.
- 독립 검산은 쌍별 세 번째 카메라 경유를 사전 조회가 아닌 양쪽 관측 완전중첩 순회로 재계산했다. 좌표변환은 앞 연구의 별도 스칼라 구현, 순위는 의사역행렬 재투영, 공식 패치 연결은 독립 할당으로 다시 구했다. 252개 구성별 대상 ×6조건=1,512개 응답 집합과 506개 개별 조건 응답 모두 일치. 같은 대응은 여러 조건/구성에 반복될 수 있다.
- 공개 파일 검증: python -B parking_reality_view/third_location_witness/verify.py. 경유·순환·중복·보류 8단위시험, 전체 쌍 집계, 파일 해시와 영상 완전 디코딩. 200프레임 시연은 전부 합성이다.
