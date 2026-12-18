# 검산·재현
- 기반 ARS01 248bf8d. 사전계획 a3b857f. 이전 모델 three-local.json SHA-256 62148c4ffc60ff3508403e19a16160d28a2a6080f68ab4807c174813e5fd9579. 위치별 예측 로컬 봉인 a36fafd8cf33c2722722e58ebf50f24eca6cb63db4abcecbe820fb27d9b5ce62. 원자료·위치별 예측·ID는 커밋하지 않았다.
- Windows 전체 체크아웃에서 Python + NumPy + SciPy. 기존 clock_geometry/three_trial.py 의 공개 CNR trial 결과와 parking_refs.py의 해시 고정 공개 참조 두 개가 필요하다. 재생성하는 경우 해당 선행 연구의 절차를 따른다. 비공개 현장 보조 실험 field는 실행할 필요가 없다. python -B parking_reality_view/anchor_transfer/freeze.py → score.py → audit.py 순. freeze에는 참조 모듈을 import하는 코드가 없다.
- 독립 검산은 대상점마다 모든 삼각형의 선형식으로 내부 여부를 탐색하고 쌍별 실제 거리를 직접 계산했다. 아핀은 의사역행렬, 비교 구현은 최소제곱. 삼각망 생성 자체는 양쪽 모두 SciPy이므로 완전히 독립된 라이브러리는 아니다. 평가에서는 9대의 패치-검출 할당을 별도 스칼라 계산으로 재구성했다. 36쌍 × (신규 4종+숨김 3종)=252개 대응 집합과 그 안의 총 344개 예측이 일치했다. 엄격 여부·기존 링크 제외·기회분모·모든 집계도 일치했다.
- 공개 파일만 가진 체크아웃: python -B parking_reality_view/anchor_transfer/verify.py. 단위시험 10종, 집계와 해시, 합성 960×540 영상 200프레임 디코딩을 검사한다. demo.py는 PIL·FFmpeg로 합성 도식만 재생성한다. 시연의 삼각형/궤적은 자료에서 따오지 않았다.
- 대상은 모델에서 검출된 위치 중 양쪽 모두 기존 시간 대응에서 빠진 경우뿐이다. 공식 위치·모든 주차면 또는 모든 차량을 자동 복원했다는 주장이 아니다. 날씨나 날짜가 달라도 여전히 한 주차장 같은 카메라다.
