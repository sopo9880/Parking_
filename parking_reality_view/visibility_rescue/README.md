# VR01 · 세 CCTV의 가림·중복 후보 검증 코드

[한국어 결과](../reports/visibility-rescue/README.md) · [주 규약](PROTOCOL_ko.md) · [보충 규약](SUPPLEMENT_ko.md) · [검토 표시 규약](AMBIGUITY_ko.md) · [선행 EB01](../evidence_bridge/README.md)

이 폴더는 운영 앱과 분리된 연구 코드다. 기준 커밋은 628f9ce다. 수동 주차면, 첫 장의 대수, 현장 정답을 주 예측기에 입력하지 않는다. 전체 고유 차량 수·시설 수량·실제 바닥 좌표는 관측만으로 정하지 않는다.

## 공개 자료만으로 확인

이 디렉터리에서 실행한다. Python 3.12를 썼다. 첫 명령은 외부 패키지, 네트워크, 녹화, 가중치 없이 작동한다. 표·그래프의 산술, 화면 내 집계, 링크 및 파일 해시를 대조한다. 비공개 원자료에서 새로 추론하는 명령은 아니다.

~~~powershell
python -B check_bundle.py
# 연구용 NumPy, SciPy, OpenCV가 있다면 합성 25개 시험
python -B -m unittest discover -s . -p "test_*.py"
# ffmpeg, ffprobe가 있다면 MP4 전체 디코딩
python -B demo.py
# 추가로 Playwright 및 로컬 Edge가 있다면 오프라인 화면 검수
python -B demo.py --check-ui
~~~

[보고서 디렉터리](../reports/visibility-rescue/README.md)의 index.html을 내려받아 열면 일곱 화면을 좌우 키로 이동할 수 있다. 실제 촬영 사진을 내장하지 않았다. 세 번째는 개발·검증·전체, 다섯 번째는 공개 자료, 여섯 번째는 촬영 분 차이를 바꿔 볼 수 있다.

## 외부 입력 없이 합성 상자로 사용

~~~python
from fusion import ThreeCameras

runner = ThreeCameras()
one = [[10, 20, 60, 70, 0.8, 2]]
empty = ([], [], [], [])
result = runner.push(0.0, [(one, one, one, one), empty, empty])
assert result["counts"] == [1, 0, 0]
assert result["unique_cars"] is None
~~~

입력은 동일 모니터의 세 패널에서 얻은 (S, U, A, I) 상자 배열이며 각 행은 x1, y1, x2, y2, 점수, 분류다. 주 후보 T의 화면 수량은 counts, 추가 수량은 added에 있다. 시간순으로 하나의 장면만 넣고 시점이나 장면이 바뀌면 재생성한다. 독립 검수용 중간 조회는 record=False로 넣는다. 과거 이력을 업데이트하지 않지만 모니터 시각은 계속 증가해야 한다. 서로 다른 패널의 위치를 직접 합치지 않는다. 카메라 간 대응 실험은 공개 CNR에 한정한다.

## 연구 PC에서만 재현

[검출기 연구의 환경 안내](../parking_detector/README.md)와 [EB01](../evidence_bridge/README.md)의 선행 관측이 필요하다. 64비트 Windows, Python 3.12, PyTorch 2.11.0+cu128, Ultralytics 8.4.191, OpenCV 5, NumPy 2.5 및 SciPy 1.18을 사용했다. 추론에는 CUDA 환경이 필요하다. 준비된 모델과 데이터가 없으면 자동 다운로드하지 않는다.

- 저장소 밖의 기존 ParkingDetectorQuality에 입력 스트림·관측과 잠금 파일, A·B_NMS·I의 가중치와 훈련 기록, PKLot 분할이 있어야 한다. 기존 연구와 같은 위치에 ParkingClockGeometry, ParkingTemporalOverlap, 주차장 공개 자료 원본, 위치 대조 기록도 필요하다. 별도의 원시 CCTV 영상 재생이나 카메라 접속은 하지 않는다.
- 로컬 결과 및 프레임별 관측은 운영 폴더나 Git이 아닌 사용자 로컬 데이터의 ParkingVisibilityRescue20261217에만 둔다. 다른 위치는 VR_WORK로 지정한다. 별도 조건을 추가할 경우 기존 결과를 덮지 말고 새 디렉터리를 쓴다. 선행 자료 위치를 바꾸면 EVIDENCE_HOME 및 검출기 연구 설정과 일치시켜야 한다.
- 로컬 실행의 경로 지정과 소켓 제한은 common.py 및 선행 localio.py에 있다. 입력 파일과 프로그램이 봉인 기록과 다르면 중지한다. Python 검증을 비활성화하는 최적화 옵션을 사용하지 않는다. 각 스크립트가 다른 선행 모듈을 불러오므로 별도 프로세스로 실행한다. run_local.py가 위치 검산 모듈 경로도 설정한다.

~~~powershell
# 현재 연구 환경의 파이썬 사용
$py = "$env:USERPROFILE/OneDrive/Desktop/parking_slot_engine/user_data/autonomous_research/venv/Scripts/python.exe"
& $py -B run_local.py                  # 로컬 예측 봉인 11종 읽기 전용 검증
& $py -B run_local.py --score          # 기존 예측으로 채점·검산, GPU 재추론 없음
# 모든 선행 자산이 있고 신규 연구 환경을 만드는 경우에만
& $py -B run_local.py --prepare --score
~~~

공개 자료 재생성은 별도 선택이다. run_local.py --score --export는 지표 JSON과 검산 JSON만 쓴다. demo.py --render는 해당 JSON에서 HTML·PNG·MP4를 다시 만든다. 기본 브라우저의 로컬 글꼴, FFmpeg 및 GPU 실행 시간에 따라 생성 바이트와 지연 통계는 달라질 수 있다. 공개 파일을 검토한 뒤에만 check_bundle.py --write로 체크섬을 다시 만든다. 기본 검사는 파일을 바꾸지 않는다.

|역할|파일|
|---|---|
|인과적 패널 보완, 중복 억제|fusion.py, companion.py|
|새 PKLot 표본, 기존 관측 재조합|fresh.py, predict.py|
|낮은 문턱 비교, 패널 동시 입력 통제|low.py, threshold_control.py, aligned.py|
|가림과 카메라 간 제한, 검토 신호|probe.py, ambiguity.py, review_check.py|
|수량·공개 차량·세 화면 채점|field.py, public_eval.py, groups.py|
|독립 수치 및 공개 범위 검증|vr_audit.py, test_visibility.py, check_bundle.py|
|원장과 정적 시연|export.py, brief.html, demo.py|

정지 사진은 시간 이력이 없어 U=S, T=J다. 시간 보완 T와 별도로 측정한 N·L·W의 후보는 서로의 입력이 아니다. 검토 신호는 위치를 확정하거나 대수를 증가시키지 않는다. 실제 주차장 관리에 적용하려면 새로운 촬영일과 독립 정답이 먼저 필요하다.
