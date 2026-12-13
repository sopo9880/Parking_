# 세 CCTV의 수량과 위치 검증 재현

[결과 보고서](../reports/overlap-evidence/README.md) · [개별 지표](../reports/overlap-evidence/metrics) · [브라우저 화면](../reports/overlap-evidence/index.html) · [이전 연구 코드](../clock_geometry/README.md)

기준 커밋은 `319483df85bcfbb4a405df975f2174a70c2c6d98`다. 자동 관측 입력, 사후 채점, 원본이 필요한 로컬 재생과 공개용 집계 출력을 분리했다. 사람이 지정한 위치를 입력하지 않는 실험과 기존 위치를 채점에 쓰는 실험을 구분한다.

## 공개 산출물만 확인

아래 명령은 저장소 루트에서 시작한다. 공개 HTML은 다운로드해 로컬 브라우저에서 열 수 있다. 깃허브 코드 화면은 HTML을 실행하지 않는다. 화살표 키로 결과 탭을 이동하며 대조군, 시점, 거리와 날짜를 선택할 수 있다. 거래처 원본 영상과 차량 정보는 이 파일에 없다.

```powershell
Set-Location parking_reality_view/overlap_evidence
py -3.12 check_bundle.py
```

공개 결과의 수치 일치와 로컬 링크를 검사하는 데는 Python 표준 라이브러리만 필요하다. 모든 단위 시험에는 NumPy·OpenCV·SciPy·psutil이 필요하다. 연구 PC에서는 Python 3.12.10, NumPy 2.5.2, OpenCV 5.0.0, SciPy 1.18.1, psutil 7.2.2, Pillow 12.3.0을 썼다. GPU 검출에만 Ultralytics 8.4.191과 PyTorch 2.11.0+cu128을 썼다. 해당 모델과 데이터의 라이선스를 준수한다.

```powershell
$py = "$env:USERPROFILE/OneDrive/Desktop/parking_slot_engine/user_data/autonomous_research/venv/Scripts/python.exe"
$env:OPENBLAS_NUM_THREADS = 1
$env:OMP_NUM_THREADS = 2
$env:YOLO_OFFLINE = 'true'
$env:HF_HUB_OFFLINE = 1
& $py -m unittest discover
```

## 자동 위치 관측 모듈

[observe_three.py](observe_three.py)의 `Observation.step`에 같은 모니터 시각의 3개 패널 검출을 한 번에 제공한다. 엔진을 다시 쓰려면 2 FPS 입력을 아래 형식의 JSONL로 저장해 실행한다. 예시의 숫자는 인터페이스 시험용이며 현장 자료와 무관하다.

```json
{"t":0,"by_camera_xyxy":{"1":[[0.10,0.20,0.24,0.45]],"2":[],"3":[]}}
```

- `t`는 0.1초 단위 정수다. 첫 5분은 0, 5, 10, …, 2995의 600묶음이 모두 필요하다. 3000에서 위치를 구성한 뒤 그 시점의 검출을 대조한다. 각 상자는 패널 왼쪽 위를 원점으로 x는 폭, y는 높이로 나눈 `[x1,y1,x2,y2]`다. 프레임마다 채널 순서와 화면 구성이 같아야 한다. 화각이나 구성이 바뀌면 새 세션을 사용한다.
- 빈 배열은 영상을 처리했지만 검출이 없었다는 뜻이다. 초기화 이후 누락된 카메라는 `null`로 보낼 수 있다. 해당 화면을 `NO_FRAME`으로 기록하고 화면 합은 생략한다. 중복·역순 프레임과 초기화 중 공백은 거부한다.
- `hits`는 화면 안의 [반복 위치 번호, 현재 상자 번호]다. **차량 ID가 아니다.** 첫 고정 시점에 `repeated_positions_xyxy`를 한 번 출력한다. `coobserved_box_sum`은 같은 모니터 시각의 상자 합이다. `unique_vehicles`, `facility_total`, `physical_xy`는 미검증이므로 비워 둔다. 단일 영상에서 날짜 간 점유 변화로 카메라를 자동 연결하는 조건을 만들 수 없다.
- 초기화의 CPU 지연 동안 새 프레임을 큐에 두는 것은 호출자의 역할이다. 이 모듈은 카메라·YOLO를 포함한 운영 서비스가 아니다. 관측 자료가 없는 주차 위치를 생성하지 않는다. 위치 구성 비용은 검출 개수와 공간 밀도에 따라 달라진다.

```powershell
& $py observe_three.py --source "$env:LOCALAPPDATA/parking-input.jsonl" --output "$env:LOCALAPPDATA/parking-observations-new.jsonl"
```

새 출력 파일을 선택한다. 카메라별 위치 출력은 로컬에만 둔다. 직접 입력 모드에는 이전 녹화나 정답 파일이 필요하지 않다.

## 기존 연구 PC에서 전체 실험 재실행

### 자료와 보관 경로

- `%LOCALAPPDATA%/ParkingClockGeometry`에 보관된 [앞 단계의 실행 결과](../clock_geometry/README.md)가 필요하다. `CLOCK_GEOMETRY`로 대체할 수 있다. 이전 실험의 세 화면·사진·자동 검출 기록은 고정된 지표 폴더의 해시와 대조한다. 다른 관측을 같은 결과로 처리하지 않는다.
- 현대 영상 입력은 `ParkingMovingCount/aisle`의 검출·회색조·원본 경로 로그와 `ParkingRealityView77`의 자동 모니터 격자다. 원본 경로가 바뀌었다면 `CLOCK_VIDEO`를 지정한다. `PARKING_WEIGHTS`는 보유 중인 YOLOv8m 가중치다. [원본 검출 설정과 해시](../reports/overlap-evidence/metrics/exact-seal.json)를 확인한다.
- 평가용 기존 자료는 저장소 루트의 역사 CSV와 이전 전사본, `ParkingRealityView82`의 정확 시각 대조·기준점, `ParkingRealityView83`의 보정 좌표 검산, 연구 55·75와 기존 두 정책 평가 기록이다. 경로 목록은 [schedule.py](schedule.py)에 있다. 과거 평가 폴더는 `PARKING_ARCHIVE`로 지정한다. 검증 프로그램의 SQLite는 열지 않는다. 로컬 영상 생성만 `ParkingHumanValidation/media`의 기존 패널 MP4 세 개를 읽는다.
- 공개 CNRPark-EXT 원자료는 이전에 확보한 [MetaPKLot](https://github.com/DSBD-Research/MetaPKLot-Dataset/tree/9218800c4eb2b7c1b17b51c8cdb07ad51686f8a2) 공개 사진 폴더와 공식 주차 위치 파일을 사용한다. `support.py --images`로 camera1~9 폴더의 상위를 넘길 수 있다. 재검증 때는 인터넷에서 영상을 내려받거나 업로드하지 않는다.
- 새 실험 기본 출력은 `%LOCALAPPDATA%/ParkingOverlapEvidence`다. 새 실행은 저장소 밖에 새 폴더를 만들어 사용한다. 영상 렌더링은 NVDEC/NVENC를 지원하는 FFmpeg, ffprobe와 맑은 고딕 글꼴을 사용한다. Edge 자동 시험은 별도 Python 3.12의 Playwright를 사용한다.

### 실행 순서

```powershell
$env:OVERLAP_EVIDENCE = Join-Path $env:LOCALAPPDATA ("ParkingOverlapEvidence-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
New-Item -ItemType Directory -Path $env:OVERLAP_EVIDENCE
function Invoke-ResearchStep {
    param([string]$Step, [string[]]$Options = @())
    & $py "$Step.py" @Options
    if ($LASTEXITCODE -ne 0) { throw "$Step failed" }
}
Invoke-ResearchStep frozen
Invoke-ResearchStep witness
Invoke-ResearchStep anchors
Invoke-ResearchStep schedule
Invoke-ResearchStep exact
Invoke-ResearchStep support
Invoke-ResearchStep history
Invoke-ResearchStep witness_score
Invoke-ResearchStep points
Invoke-ResearchStep stability
Invoke-ResearchStep public
Invoke-ResearchStep patch_loss
Invoke-ResearchStep peer
Invoke-ResearchStep support_score
Invoke-ResearchStep observe_three -Options '--check-replay'
Invoke-ResearchStep local_playback
py -3.12 monitor_check.py
Invoke-ResearchStep verify
```

각 실험을 따로 재실행할 때도 선행 해시와 입력이 필요하다. Python의 `-O` 최적화는 사용하지 않는다. `schedule`은 평가용 시각만 전달한다. `exact`는 대조 시각 원본의 **세 패널 전체**를 처리하고, `points`가 나중에 위치 및 정답을 대조한다. `support`는 제안 검증에 현재 화면과 이전 15일 관측만 쓴다. `support_score`에서 채점한다. 대상 사진보다 뒤에 찍힌 소스까지 포함한 결과는 오프라인 진단으로 분리한다.

로컬에서 `monitor-private.html` 및 같은 폴더의 `positions-private.mp4`를 확인할 수 있다. 방향키 한 칸은 0.5초, 스페이스는 재생 전환이다. 확대는 추가 원본 해상도를 제공하지 않는다. MP4는 초기화 전 고정 위치를 숨긴다. 모바일 화면과의 레이아웃 호환성은 브라우저 시뮬레이션으로만 확인했다.

### 공개 요약 다시 만들기

아래 명령은 연구 폴더의 공개용 산출물을 다시 만든다. 새 실행 후 Git에 올리기 전에 본문과 새 지표를 대조한다.

```powershell
Invoke-ResearchStep publish
py -3.12 demo.py
py -3.12 check_bundle.py
```

`publish.py`는 허용한 집계 파일만 읽는다. `demo.py`는 집계 HTML을 Edge에서 실제 실행하여 PNG 및 MP4를 만든다. `--check`를 쓰면 공개 영상을 다시 만들지 않고 조작만 확인한다. 원본, 검출 배열, 시간표, 평가용 기초 기록, 타임라인, 현장 재생본은 게시 대상이 아니다. 주요 실험 순서와 실패 판단은 [연구 기록](LOG_ko.md)에 남겼다.
