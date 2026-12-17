# OP01 · 주차면 입력 없는 가림 대조

[결과 요약](../reports/occlusion-probe/README.md) · [상세 판정](../reports/occlusion-probe/validation.md) · [사전 규약](PROTOCOL_ko.md) · [별도 전이](TRANSFER_ko.md)

같은 차량의 일부를 새 차로 세는지, 진짜로 다른 위치를 찾는지 비교한 오프라인 연구다. 9da498d의 파일 구조를 이용한다. 실제 영상이나 모델을 공개 저장소에서 설치하거나 가져오지 않는다. 주 후보 P는 채택하지 않았다.

## 공개 검산

저장소를 받은 뒤 이 폴더에서 실행한다. 공개 수치·해시 검사는 Python 3.12 표준 라이브러리만 쓴다. 합성 단위 시험은 NumPy·SciPy가 필요하다. 실제 자료·GPU·계정 없이도 된다.

~~~powershell
python -B check_bundle.py
python -B -m unittest discover -s . -p 'test_*.py'
~~~

[대화형 설명](../reports/occlusion-probe/index.html)은 파일을 받아 열면 된다. 가림 실험 탭의 네 버튼은 합성 원리를 보여 주며 네트워크를 사용하거나 실제 영상을 표시하지 않는다. [MP4](../reports/occlusion-probe/OP01.mp4)는 이 화면의 60초 녹화다.

~~~powershell
# 로컬 FFmpeg와 ffprobe가 있는 경우
python -B demo.py
# 추가로 Playwright와 Edge가 있으면 여섯 화면 크기와 단추·키보드 검사
python -B demo.py --check-ui
~~~

시연을 다시 만들 때만 demo.py --render를 쓴다. check_bundle.py --write는 검산 후에 한해 체크섬 파일 자체를 제외한 두 OP01 폴더의 목록을 다시 만든다. 일반 확인에는 두 생성 옵션 모두 필요 없다.

## 원자료 보유 환경

실험 환경은 Windows, Python 3.12, PyTorch 2.11.0+cu128, Ultralytics 8.4.191, OpenCV 5.0.0, Transformers 5.27.1이다. 원본 입력은 [기존 검출기](../parking_detector/README.md)와 [VR01](../visibility_rescue/README.md), [CM01](../consensus_memory/README.md)의 로컬 봉인 자료다. 해당 코드와 원래의 데이터 이용 조건이 적용된다. 자료·가중치가 없으면 실행을 중단한다.

- EVIDENCE_HOME, VR_WORK, CM_WORK는 선행 데이터 위치다. OP_WORK는 이번 연구의 새 로컬 전용 폴더로 기본 위치는 로컬 앱 데이터 아래 ParkingOcclusionProbe20261217이다. 저장소 안이나 동기화·공유 폴더를 사용하지 않는다.
- op_inputs.py는 이전 봉인 해시와 입력 바이트, op_predict.py는 각 패널의 입력·가중치·코드에 묶인 복구 기록을 확인한다. 동일한 봉인이 있으면 예측을 건너뛴다. 다른 실험은 별도의 OP_WORK에만 기록한다. op_transfer.py는 기존 모델 3종으로 5개 조건을 별도로 실행하고 같은 가림 검사를 적용한다.
- 현장 대수 정답과 이전 위치 검수점은 예측 코드에 제공하지 않는다. 사후 진단은 예측을 고치지 않는다. 아래 집계 재현은 개별 행을 게시하지 않으며, 다른 환경에서 GPU 추론을 새로 하면 반올림 등으로 바이트가 달라질 수 있다.

~~~powershell
# 최초 예측이 없는 경우에만 실행
python -B op_predict.py
python -B op_transfer.py
# 이미 저장된 모든 예측을 검증하고 다시 채점·검산한 뒤 게시 집계와 비교
python -B op_report.py --recompute
# 로컬 요약이 있는 경우 게시 수치와 비교만
python -B op_report.py
~~~

공개 집계는 op_report.py --export로 만들었다. op_field.py의 현장 평가는 첫 30개와 나머지 94개를 분리한다. op_public.py는 자료별 일대일 상자 대응과 같은 표본의 짝 재표집을 수행한다. op_extra.py는 신규 원본·중복 민감도, op_audit.py는 원래 CSV와 희소 이분 그래프의 별도 계산, posthoc.py는 결과 열람 이후의 공간 집중도와 전체 화면 대조를 담당한다. 사전 문서의 전체 90건·평가 42건 구분은 [일지](../reports/occlusion-probe/journal.md)를 참고한다.

<a id="local-review"></a>
## 다음 단계 · 24개 시점 전체 검수

아래 준비 명령은 사람의 수량 정답을 읽지 않고, 실제 화면을 복사하거나 외부로 보내지 않는다. OP_WORK 아래 review에 비공개 대응표와 두 개의 빈 양식을 두고, 기존 응답이 있으면 덮어쓰지 않는다. 두 검수자는 대응표·다른 검수표·모델 결과를 보지 않고 독립적으로 입력한다.

~~~powershell
python -B review_queue.py
# 권한이 있는 로컬 환경에서만 특정 시점(1~24)을 순서대로 직접 열어 볼 때:
python -B review_queue.py --view 1
~~~

선택된 6개 전후 쌍은 전체 화면에서 두 상자가 유지된 채 승인만 뒤집힌 사례다. 나머지는 두 상자가 함께 보이지 않은 경우 4개, 두 상자가 보이면서 승인한 경우와 보류한 경우 각각 4개다. 결과가 알려진 어려운 사례를 고른 것이므로 이 24개 시점으로 전체 정확도를 추정하지 않는다.

선택적 보기 명령은 로컬 화면에 모델 표시 없이 패널 한 장씩 보여 준다. 키를 누르면 다음 화면, Esc는 종료다. 각 양식은 화면 72개다. 각 패널의 보이는 차량 전체에 대해 대수와 원본 픽셀의 [왼쪽, 위, 오른쪽, 아래] 상자, 불확실한 영역과 검수 완료 여부를 분리한다. 번호판·얼굴·식별자는 기록하지 않는다. 가려져 판단할 수 없는 영역은 0대로 두지 않는다. 두 사람의 누락·중복·경계 판정 차이를 먼저 해결한 뒤 비교한다. 같은 차량의 카메라 간 중복은 별도의 노출 시각·대응 근거 없이는 판정할 수 없다.

이번에 확인한 것은 24개 시점과 원본 72패널의 해시, 검수표 구조, 로컬 표시 지원이다. 수동 판독과 카메라 간 연결은 수행하지 않았다.

### 기존 줄바꿈과 재현

선행 폴더의 일부 파일은 마지막 줄만 CRLF였고 원본 바이트 해시가 봉인에 포함되어 있다. op_replay.py는 검산에 한해 다섯 선행 의존 파일에서만 알려진 줄바꿈으로 메모리상 변환한다. 기존 검증기가 원래 SHA-256과 모든 설정을 그대로 검사하며, 과거 원본과 예측 코드에는 쓰지 않는다. 실제 GPU 재생성은 바이트가 다른 복제본에서 새 OP_WORK를 사용한다.
