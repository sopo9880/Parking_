# 세 CCTV의 화면 간 위치 예측 연구 재현

[결과와 채택 판단](../reports/temporal-overlap/README.md) · [집계 대시보드](../reports/temporal-overlap/index.html) · [시연](../reports/temporal-overlap/comparison.mp4)

## 결과부터 보기

- 현장 영상 없이도 **보고서 폴더의 index.html**을 내려받아 브라우저로 열 수 있다. 모든 수치와 도표가 파일 안에 있다. GitHub 웹에서 HTML의 원문만 보이면 파일로 저장해서 연다. 두 번째 탭에서 6개 방향과 4개 공백 길이를 선택한다.
- 현장 연구 PC에서 **Start_Overlap.bat**를 실행하면 [로컬 뷰어](http://127.0.0.1:8791/)가 열린다. 같은 프로그램이 열려 있으면 기존 서버를 사용한다. 서버 창에서 Ctrl+C를 누르면 종료한다. 127.0.0.1에만 연결한다.
- 좌하의 움직임을 입력으로 사용하고 좌상의 최근 1초를 가린 경우다. 세 번째 우하 화면은 관찰용이다. 검출이 나타나는 시점을 고르지 않고 순서대로 측정했다. 뷰어의 기본 시점은 검증 구간 첫 이동 후보 3초 전이다. 이전·다음 이동은 채점 후 만들어진 탐색 기능이다.
- R 또는 **실제 화면 확인**으로 창 선택 후 화면을 열어 본다. A·B·C 카드를 고르면 관심 영역이 바뀐다. 스페이스는 재생·정지, 화살표는 0.5초씩 이동이다. 영상은 보관된 864×486 보정 패널 2 FPS이고 662~1230초에서 판독 결과를 표시한다. 최근 1초를 숨기는 조건은 각 시점마다 새로 적용된다. 실시간 장치의 장애 기록이 아니다.
- 로컬 전용 출력은 %LOCALAPPDATA%\ParkingTemporalOverlap에 있다. execution.png, demo.mp4, replay-private.json, 원본에 대응되는 좌표, 각 검출 로그는 공유하지 않는다. 이 뷰어는 사람 검증용 프로그램과 별도 포트와 별도 저장소를 쓰며 검증 데이터베이스를 열지 않는다.

## 환경과 입력

기준 커밋 1872fd5705440a4bf2dead4de2453f725dc9537d. Windows, Python 3.12.10, NumPy 2.5.2, SciPy 1.18.1, opencv-python 5.0.0.93, Ultralytics 8.4.191, PyTorch 2.11.0+cu128, psutil 7.2.2에서 실행했다. 실행 화면 녹화는 Python 3.12의 Playwright 1.64.1, Edge, FFmpeg 9.0, ffprobe를 썼다. 녹화 이외에는 Playwright가 필요 없다. 동일한 CUDA 환경과 로컬 YOLOv8m 가중치를 사용한다.

|필요 파일|사용 범위|
|---|---|
|ParkingMovingCount/aisle의 capture.json, gray.npy, detections.jsonl|기존 2·5 FPS 시각 합집합 캐시 7,381개. 0.1초가 키 단위. 시각별 좌상·좌하·우하 순서의 회색 216×122와 864×486 좌표 검출 상자|
|ParkingHumanValidation/media의 top_left.mp4|현장 창 검출 대조, 로컬 뷰어. 읽기 전용|
|같은 경로의 bottom_left.mp4와 bottom_right.mp4|로컬 뷰어 전용. 읽기 전용|
|YOLOv8m|SHA-256 5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5. 원래 캐시는 배치 3, 이번 창·전체 화면 재실행은 1|
|공개 자료 5개 파일 또는 범위|[datasets.py](datasets.py)에 공개 URL과 SHA-256을 명시했다. 라이선스와 인용은 [보고서](../reports/temporal-overlap/README.md) 참고|

PS 명령은 이 폴더에서 실행한다. 새 환경에서는 `$py`와 `$weight`만 설치 위치에 맞춘다. 현장 자료가 없는 PC에서는 공개 자료와 테스트만 실행 가능하다. 현장 전용 모델 다운로드나 네트워크 서비스가 필요하지 않다. 외부로 요청하는 코드는 별도로 실행하는 공개 데이터 다운로드뿐이다.

~~~powershell
$base = "$env:USERPROFILE/OneDrive/Desktop/parking_slot_engine"
$py = "$base/user_data/autonomous_research/venv/Scripts/python.exe"
$weight = "$base/yolov8m.pt"
$archive = "$env:LOCALAPPDATA/ParkingMovingCount/aisle"
$media = "$env:LOCALAPPDATA/ParkingHumanValidation/media/top_left.mp4"
$env:OPENBLAS_NUM_THREADS = "1"
$env:HF_HUB_OFFLINE = "1"
$env:YOLO_OFFLINE = "true"
& $py -m unittest discover -v
~~~

현재 연구 PC에서 기존 산출물을 재사용하려면 추론을 다시 실행할 필요가 없다. 별도 재현 시 새 로컬 경로로 `$env:OVERLAP_OUT`을 지정하면 그 경로에 결과가 저장된다. 경로는 Git 저장소와 동기화 폴더 바깥으로 지정한다. 재현 지표의 벽시계·파일별 저장 해시는 실행마다 달라질 수 있다. 프레임 공급, GPU와 라이브러리 버전이 달라지면 검출 결과도 달라질 수 있다.

### 현장 자료

~~~powershell
& $py field.py $archive
& $py diagnose.py $archive
& $py blind.py $archive
& $py trigger_audit.py $archive
& $py crop.py $archive $weight $media
& $py crop_audit.py
& $py local_data.py
~~~

field.py는 개발과 검증에서 차분을 별도로 시작한다. blind.py는 목표 화면이 숨겨진 구간의 현재 위치 없이 창을 결정해 windows-local.npz로 저장하고 그 SHA-256을 기록한 뒤 전체 검증 검출을 대조한다. crop.py도 roi-local.npy를 먼저 쓰고 같은 프레임의 새 검출과 비교한다. 모델 가중치를 변경하면 중지한다. 원시 결과를 익명 통계와 구분해 보관한다.

### 공개 자료와 보완 진단

~~~powershell
# 최초 내려받을 때만 --download를 사용한다. WILDTRACK은 주석과 ZIP 색인 범위만 읽는다.
& $py datasets.py --download
& $py datasets.py
& $py identity.py
& $py epfl.py
& $py epfl_crop.py $weight
# 현장과 공개 자료 모두 준비한 뒤 실행
& $py complement.py $archive
~~~

EPFL 창 검출 원장이 이미 있으면 `& $py epfl_crop.py $weight --score-only`로 검출을 다시 실행하지 않고 점검할 수 있다. 기존 JSON에 썼던 전체 소요 시간은 이 모드에서는 기록하지 않는다. 기존 결과를 그대로 확인할 때에는 아래의 verify.py를 권장한다. 배포처 파일이 변경되거나 범위 요청이 지원되지 않으면 해시 검사를 우회하지 않는다.

### 검증과 배포

~~~powershell
# 보고서 폴더에 허용된 집계 파일만 생성
& $py publish.py
# 실행 후 아래 녹화·검증 명령은 두 번째 창에서 같은 변수 설정으로 실행
py -3.12 serve.py --quiet
~~~

~~~powershell
py -3.12 demo.py local
py -3.12 demo.py public
& $py verify.py $archive --browser
~~~

검증 스크립트는 로컬 로그와 게시 숫자를 대조하고 기존 창을 재채점하며 EPFL 결과가 보관된 검출에서 재현되는지 확인한다. 브라우저 옵션은 3개 영상, 탐색·배속·표시 상태, 공개 탭의 동작을 기록한 다음에 사용한다. 공개 녹화 세션은 /summary에만 접근할 수 있다. 호스트 검사, 파일 경로 제한, 바이트 단위 읽기와 외부 자산 제한도 시험한다. 브라우저 자동화를 사용한 실행 점검이며 현장 영상을 AI에게 전달하거나 사람 정답을 생성하지 않는다.

## 시험별 문서

1. [1차 사전 규약](PROTOCOL_ko.md)에서 방향별 선별과 양방향 판정을 고정했다.
2. [공개 자료 및 대조 실험](PUBLIC_PROTOCOL_ko.md)은 별도의 원인 진단이다.
3. [연속 탐색창](BLIND_WINDOW_ko.md)은 현장 집계 결과를 확인한 뒤 정한 가림 모의시험이다.
4. [현장 검출 비교](CROP_TEST_ko.md)와 [EPFL 공개 차량 검출 비교](EPFL_CROP_ko.md)는 탐색창을 실제로 잘라 검출한다.
5. [추가 상자 감사](ADDITIONAL_ko.md)와 trigger_audit.py의 시점 선택 진단은 같은 저장 결과를 해석한다. 1차 평가를 갱신하지 않는다.
