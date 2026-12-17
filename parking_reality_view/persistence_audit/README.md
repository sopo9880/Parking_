# PA01 · 시간 순서와 영상 무늬로 차량 재관측 검증

[결과 요약](../reports/persistence-audit/README.md) · [검증표](../reports/persistence-audit/validation.md) · [사전 규약](PROTOCOL_ko.md) · [후속 실험](WITNESS_ko.md) · [시연 영상](../reports/persistence-audit/PA01.mp4)

모델을 배포하지 않는 오프라인 연구다. 기존 H가 내놓은 각 화면의 차량 위치를 시간 순서대로 처리한다. PA01-F와 W의 추가 PKLot 자료에서는 YOLO26m 일반 NMS를 기준으로 시작한다. 다른 검출기와의 일치나 비슷한 무늬는 정답이 아니다. 현장 3화면의 합을 시설의 고유 차량 수로 바꾸지 않는다.

## 공개 파일만으로 확인

저장소를 받은 뒤 이 폴더에서 실행한다. 아래 첫 줄은 Python 3.12 표준 라이브러리만 사용한다. 합성 실험과 단위 시험은 NumPy, SciPy 및 OpenCV가 필요하다. 이 경로에는 가중치, 계정, 원본, GPU가 필요 없다.

~~~powershell
python -B check_bundle.py
python -B -m unittest discover -s . -p 'test_*.py'
python -B pa_sim.py
# Tk 창을 만들 수 있는 로컬 세션에서만: 실제 검수 자료가 아닌 합성 두 장으로 숨김 검사
python -B smoke_review.py
~~~

[대화형 설명](../reports/persistence-audit/index.html)을 받아 열면 좌우 화살표 또는 목차로 이동한다. ‘작동 예시’ 네 버튼은 차 한 대와 고정 표지판의 합성 입력으로 실제 보정 코드를 실행해 확인한 네 상태를 도식화한다. 초록·주황 표시는 합성 장면의 정답을 설명하는 용도다. 이 예에서 검출기 입력 상자는 사람이 정했으므로 모델의 인식 성능을 재는 실험이 아니다.

~~~powershell
# FFmpeg와 ffprobe가 있으면 MP4 전체 디코딩과 합성 화면 구분 검증
python -B demo.py
# Playwright와 로컬 Edge가 있으면 오프라인 렌더링과 UI 조작 검사
python -B demo.py --check-ui
~~~

새 시연을 만들 때만 demo.py --render를 사용한다. 그 뒤 모든 변경을 검토하고 check_bundle.py --write로 두 폴더의 공개 해시 목록을 재생성한다. 해시 목록 자신은 제외된다.

## 기존 원자료를 가진 환경에서만

이전 [검출기](../parking_detector/README.md), [CM01](../consensus_memory/README.md), [OP01](../occlusion_probe/README.md)과 같은 비공개 입력·주석·봉인·가중치 및 해당 이용 조건이 필요하다. 새 다운로드·학습·외부 판독을 하지 않는다. 검증 환경은 Windows, Python 3.12, NumPy 2.5.2, OpenCV 5.0.0, PyTorch 2.11.0+cu128, Ultralytics 8.4.191, Transformers 5.27.1이다. GPU 관련 버전이 달라지면 부동소수점 결과가 달라질 수 있다.

- 이전 자료 환경 변수 EVIDENCE_HOME, VR_WORK, CM_WORK, OP_WORK 및 PARKING_METAPKLOT을 그대로 사용한다. PA_WORK 기본값은 로컬 앱 데이터 아래 ParkingPersistenceAudit20261217이다. 작업 폴더는 저장소 밖, 공유·백업·동기화되지 않는 로컬 전용 디렉터리여야 한다. 분석 프로세스는 이전 연구의 네트워크 연결 차단 규칙을 상속한다.
- 원래 파일과 주석을 덮어쓰지 않는다. 같은 설정과 파일 해시가 맞으면 기존 봉인을 쓴다. 불일치 시 덮어쓰지 말고 원인을 찾거나 별도 PA_WORK에서 새 실험을 진행한다. OP01 원본의 줄바꿈 대조는 기존 op_replay.py가 메모리에서 수행한다.
- 시간 보정의 확정 출력은 PA_WORK 아래 temporal에 있다. 읽기에는 pa_predict.forecast를 사용한다. 최상위 fresh.json은 **보정 전 원출력**이다. 과거 시험 중 나온 최상위 site.json, epfl.json은 확정 결과가 아니다. 검산에 사용하지 않는다.
- 모델을 재실행하지 않고 저장된 수치만 대조하려면 pa_report.py를 실행한다. 모든 로컬 봉인이 있다면 아래 순서로 각 단계를 다시 확인할 수 있다. 그래픽 화면을 띄우거나 원본을 저장소에 쓰지 않는다.

~~~powershell
python -B pa_fresh.py
python -B pa_predict.py
python -B pa_field.py
python -B pa_public.py
python -B pa_lineage.py
python -B pa_extend.py
python -B pa_witness.py
python -B pa_secondary.py
python -B pa_audit.py
python -B pa_report.py
~~~

pa_fresh와 pa_extend는 기존 표본을 제외하고 432장과 후속 180장을 분리한다. pa_predict와 pa_witness는 후보를 생성해 먼저 봉인한다. pa_field, pa_public, pa_secondary는 현장·외부 자료를 정답과 대조하고 pa_lineage는 사후에 복원 이전의 관측을 살핀다. pa_audit는 원래 수량 기록, 별도 자료 선별 재구성, 위치 거리, 희소 그래프 대응과 조합 산술을 점검한다. pa_report는 공개 집계와 일치하는지 확인한다. 의도적으로 집계를 갱신할 때만 --export를 사용한다. 내보내기 전 숫자·분모 검사와 이후 공개 파일 검토가 모두 필요하다.

<a id="blind-review"></a>
## 현장 독립 검수용 로컬 도구

[기존 OP01 검수 목록](../occlusion_probe/README.md#local-review)이 있는 승인된 로컬 환경에서만 사용한다. 이 브랜치에 영상이나 개인별 검수표는 없다. 24개 시점은 어려운 사례를 의도적으로 고른 표본이다. 사람 두 명이 실제로 따로 읽고, 두 결과의 차이를 해결하기 전에는 정답으로 쓰지 않는다.

~~~powershell
# 비공개 검수 현황만 요약. 창이 열리지 않는다.
python -B pa_review.py
# 각자 자기 차례에만 하나씩 실행한다. 72패널의 제시 순서가 서로 다르다.
python -B pa_review.py --annotate first
python -B pa_review.py --annotate second
~~~

1. 두 검수자는 모델의 결과·시점 분류·다른 사람의 응답을 보지 않는다. 도구는 장면을 다시 추론하거나 추천 상자를 표시하지 않는다.
2. 왼쪽 버튼으로 차량 한 대씩, 오른쪽 버튼으로 판독하기 어려운 구역을 드래그한다. Z로 마지막 상자를 취소한다. 식별자·차량 번호·얼굴은 기록하지 않는다. 보이는 차량이 없음을 확인한 경우에만 대수 0을 확정한다.
3. 가림·잘림 등으로 수량이나 위치를 확정할 수 없으면 ‘불확실로 기록’을 사용한다. 불확실 구역이 남으면 전수 완료로 제출할 수 없다. Esc로 중간에 닫으면 제출한 화면까지만 보존한다.
4. 제출 전 확인한다. 저장은 PA_WORK의 blind 아래 검수표별 새 파일에만 하며 기존 OP01 대응표·빈 검수표·제출 결과는 덮어쓰지 않는다. 이 저장 방식은 같은 PC의 두 폴더를 논리적으로 구분할 뿐이며 사람 두 명의 신원이나 독립성을 인증하는 시스템이 아니다.
5. 두 기록의 대수와 모든 상자가 IoU .50으로 서로 일대일 대응했는지를 요약한다. 일치조차 자동 정답으로 삼지 않는다. 검수자가 따로 불일치와 누락을 해결하고 새로운 표본으로 재검증한다. 이 도구는 위치 평가용으로 주차면을 지정하지 않는다. 화면 간 동일 차량 판정에는 별도의 동기화·주행 근거가 필요하다.
