# 세 대의 고정 카메라에서 반복 주차 위치를 자동으로 찾는 실험

[연구 보고서](../reports/clock-geometry/README.md) · [요약 JSON](../reports/clock-geometry/metrics.json) · [실행 화면](../reports/clock-geometry/overview.png) · [공개 결과 화면](../reports/clock-geometry/index.html)

로컬 Python 프로그램이다. 세 화면에 보이는 차량 상자와 반복 위치의 연결 후보만 계산한다. 사용자가 주차면·통행로·카메라 대응점을 입력할 필요가 없다. 주차장 전체 수량, 동일 차량 ID 및 미터 좌표 필드는 비워 둔다. 이 도구는 연구용이고 운영 카운터에 연결하지 않는다.

## 빠른 시작

Windows의 PowerShell에서 이 디렉터리로 이동한다. 예시의 경로는 연구 PC의 기본 배치다. 다른 장비에서는 Python 실행 파일, 가중치와 자료 위치를 조정한다. 프로젝트 루트에서 시작한다.

```powershell
Set-Location parking_reality_view/clock_geometry
$system = "$env:USERPROFILE/OneDrive/Desktop/parking_slot_engine"
$py = "$system/user_data/autonomous_research/venv/Scripts/python.exe"
$meta = "$system/user_data/datasets/metapklot_cnr/upstream_full"
$frames = "$meta/CNRPark-EXT"
$weights = "$system/yolov8m.pt"
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_OFFLINE = '1'
$env:YOLO_OFFLINE = 'true'
$env:CLOCK_GEOMETRY = "$env:LOCALAPPDATA/ParkingClockReplay-" + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $py -m unittest test_study test_assist
```

- 사진 없이 실행되는 단위 시험 28건은 Python 3.12, NumPy, SciPy, OpenCV, psutil을 이용한다. Windows 연구 환경에서 Python 3.12.10, numpy 2.5.2, scipy 1.18.1, OpenCV 5.0.0, psutil 7.2.2로 시험했다. 원본 사진 검출은 ultralytics 8.4.191, torch 2.11.0+cu128, 로컬 RTX 5060 Ti로 실행했다. 가중치 SHA-256은 `5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5`다. 가중치는 별도 준비하고 라이선스 조건을 지킨다.
- 전용 결과 폴더를 지정하지 않으면 `%LOCALAPPDATA%/ParkingClockGeometry`에 저장한다. 이 PC의 실제 완료 결과는 기본 폴더에 있다. 새로 재현할 때 위 예시처럼 빈 폴더를 사용한다. 모델·화면 좌표·검출 로그·저장 영상은 모두 로컬 전용이다.
- 별도 입력을 사용하는 최소 실행은 다음 중 한 방식만 선택한다. 각 출력은 새 폴더여야 하며 저장소 안쪽을 거부한다. 폴더에는 `camera1`, `camera2`, `camera3`를 두고, 각 사진 이름을 `YYYY-MM-DD_HH_MM_00.jpg` 형식으로 둔다. JPG, JPEG, PNG를 지원한다. 동일 카메라의 같은 분에 두 장 이상 넣지 않는다. 같은 카메라가 같은 위치를 유지하고 세 화면의 기록 시각이 비교 가능해야 한다. 이 조건을 확인하지 못한 경우 시간 정렬을 신뢰할 수 없다.

```powershell
& $py run_three.py --folder "$env:LOCALAPPDATA/ThreeCameraFrames" --weights $weights --output "$env:CLOCK_GEOMETRY/photo-private"
# 또는 이미 검출한 세 화면
& $py run_three.py --jsonl "$env:LOCALAPPDATA/ThreeCameraBoxes.jsonl" --output "$env:CLOCK_GEOMETRY/box-private"
```

각 JSONL 행은 `cam`(양의 정수), `day`(YYYY-MM-DD), `minute`(0~1439), `boxes`(0~1로 정규화한 x1,y1,x2,y2, 선택적으로 신뢰도와 클래스) 네 키만 허용한다. 미검출 시 `[]`를 입력한다. 카메라별로 같은 날짜에 같은 분을 중복 입력하면 실패한다. 좌표는 각 영상의 가로·세로로 각각 나눈다. 필터링이 끝난 차량 상자를 입력한다. 객체 ID나 점유 정답은 받지 않는다.

세 카메라에 공통인 첫 15일을 자동 초기화에 쓴다. 이후의 날짜에서만 5분 이내에 찍힌 사진을 세 장씩 묶어 평가한다. 15일 자체가 충분한 정보나 동기화를 보장하지 않는다. 이보다 짧으면 위치 연결 없이 화면별 상자만 제공한다. 서로 다른 날짜를 갖춘 새 설치를 시험할 때 채널 번호를 중간에 바꾸지 않는다. 매일 관측 시각이 겹치지 않거나 늘 주차된 곳은 공통 위치를 찾기 어렵다.

|로컬 파일|뜻|
|---|---|
|observations.jsonl|화면별 차량 검출, 공통 차량 ID 없음|
|locations.json|카메라별 대표 상자와 공통 주차 위치 후보, 또는 자료 부족 상태|
|bundles.jsonl|화면별 상자, 대표 위치의 관측, 연결, 단순 합, 주차 위치 수 추정|
|summary.json|처리 시간과 입력 해시, 집계 상태|

`candidate_location_count`는 자동으로 찾은 위치 중 해당 묶음에서 차량이 관측된 위치의 수다. `unique_vehicles`, `facility_total`, `physical_xy`는 null로 유지한다. `unmatched_boxes`에는 이동 차량과 일치하지 않은 주차 차량이 포함될 수 있다. 전체 사진을 받는 `run_three.py`의 시각 조합은 오프라인이다. 현재 시각에서 이미 받은 한 묶음만 처리할 때는 `three.py`의 build와 snapshot을 분리한다.

```powershell
& $py three.py build "$env:LOCALAPPDATA/ThreeCameraBoxes.jsonl" "$env:CLOCK_GEOMETRY/mapping-local.json"
& $py three.py snapshot "$env:LOCALAPPDATA/CurrentThree.jsonl" "$env:CLOCK_GEOMETRY/mapping-local.json" --out "$env:CLOCK_GEOMETRY/current-local.json"
```

### 번호 순서에 민감한 연결을 남겨 두는 별도 버전

원래 프로그램을 보존했다. 세 카메라의 같은 데이터와 같은 사진 묶음에서 카메라의 번호만 달라질 때 6가지 조건 모두에서 동의한 위치만 연결하는 대조를 추가했다. `steady.py`의 기본 후보 이름은 유지하되 `unstable`과 `alternatives`를 별도로 보고한다. `order_sensitivity`는 여섯 배정에서 계산한 추정치의 최솟값과 최댓값이다. 오류 한계나 시설 전체 수량의 범위를 뜻하지 않는다. 일부 연결을 유예하면 교집합 방식의 추정치가 이 최댓값보다 높을 수 있다.

```powershell
& $py steady.py build --observations "$env:LOCALAPPDATA/ThreeCameraBoxes.jsonl" --model "$env:CLOCK_GEOMETRY/steady-local.json"
& $py steady.py snapshot --observations "$env:LOCALAPPDATA/CurrentThree.jsonl" --model "$env:CLOCK_GEOMETRY/steady-local.json" --output "$env:CLOCK_GEOMETRY/steady-result-local.json"
```

## 연구 결과 재현

실험별 규약과 결과를 [보고서](../reports/clock-geometry/README.md) 및 [시간과 이동 검증](../reports/clock-geometry/motion.md)에 연결했다. 아래 블록은 목적이 다른 별도 시험이다. 현장 원본은 공개 실험에 필요하지 않다. 공개 자료 다운로드는 별도 단계에서 공개 URL과 고정 해시만 사용한다. 로컬 영상을 업로드하는 코드가 없다.

### 1. 공개 주차장 CNRPark-EXT

[MetaPKLot 저장소의 특정 리비전](https://github.com/DSBD-Research/MetaPKLot-Dataset/tree/9218800c4eb2b7c1b17b51c8cdb07ad51686f8a2)에서 CNRPark-EXT 원화면과 annotations/original/cars/CNRPark-EXT를 준비한다. 1차 추론 완료 후 공식 [CNRPark](https://cnrpark.it/) 전역 번호 및 위치 CSV를 다운로드해 채점한다. 후속 실험은 정답 공개 이후 설계한 개발 비교다.

```powershell
& $py parking_detect.py --frames $frames --weights $weights
& $py parking_infer.py
& $py parking_groups.py
& $py parking_score.py --download
& $py decomposition.py
& $py instance_audit.py --meta $meta
& $py three_trial.py trial
& $py three_score.py
& $py link_audit.py
& $py reduced.py --frames $frames --weights $weights
& $py burden.py eight reduced score
& $py assist.py
& $py assist_score.py
& $py order.py
& $py order_score.py
& $py steady.py seal
& $py steady_score.py
& $py steady_check.py
& $py run_three.py --cnr-replay --output "$env:CLOCK_GEOMETRY/cli-private"
& $py local_demo.py parking --frames $frames
```

### 2. 현대 주차장 내부 자료

연구 PC에서만 실행한다. FFmpeg와 ffprobe, CUDA 10비트 영상 디코딩, Pillow 12.3.0 및 Windows 한글 글꼴이 필요하다. 원본은 보관된 FFmpeg 로그로 찾거나 `CLOCK_VIDEO` 환경 변수로 지정한다. 자동 모니터 격자와 바닥선 후보는 연구 77·78의 기존 캐시다. 운영자 좌표나 검증 SQLite를 읽지 않는다.

- `%LOCALAPPDATA%/ParkingMovingCount/aisle`의 detections.jsonl, ffmpeg.log
- `%LOCALAPPDATA%/ParkingRealityView77/study77-original/metrics.json`의 monitor_grid
- `%LOCALAPPDATA%/ParkingRealityView78/analysis/validation`의 val1·val2 재구성과 배경
- 로컬 전용 시연에서만 `%LOCALAPPDATA%/ParkingHumanValidation/media`의 보정 MP4 세 개를 읽는다. 사람 응답 파일은 사용하지 않는다.
- archive.py는 이 연구용 원본 폴더와 지정한 비교용 CCTV 파일만 조사한다. 다른 PC에서 원본 구성이 다르면 같은 결과를 기대할 수 없다.

```powershell
& $py base.py
& $py clock.py discover extract validate
& $py refresh.py
& $py clock_controls.py
& $py integrity.py
& $py archive.py
& $py site_trial.py train
& $py site_trial.py test
& $py audit.py
& $py three_trial.py field
& $py local_demo.py field
```

### 3. 이동 차량·보행자·합성 대조

[앞선 연구의 읽기 모듈](../temporal_overlap/datasets.py)을 사용한다. 공개 자료 캐시는 `%LOCALAPPDATA%/ParkingTemporalOverlap/public`이다. 연구용 데이터 이용 조건을 준수한다. 서버가 범위 요청을 허용하지 않거나 원본 체크섬이 달라지면 다운로드가 중단된다.

```powershell
& $py synthetic.py
& $py -c "from observations import datasets; [datasets.download(k) for k in ['wt-head','wt-index','synthehicle.gt']]"
& $py public_infer.py --workers 3
& $py public_score.py
& $py spatial_score.py
& $py road.py download infer score
```

### 4. 무결성 검사와 공개 자료 생성

앞 세 실험 결과가 모두 있을 때 실행한다. `verify.py`는 기초 단위 시험 24건과 실제 캐시 검증을 수행하며, 보조 위치 시험 4건은 상단 명령에 포함되어 있다. `--check-cli`는 공개 사진 세 장에서 GPU 검출을 실제로 재실행한다. PC, 정밀도, 라이브러리 및 난수 실행 구현의 차이로 임계값 주변 결과가 달라질 수 있다. 생성 시간은 원실행 해시의 일부이므로 다른 PC에서 파일 해시 자체의 일치를 기대하지 않는다.

```powershell
& $py verify.py --check-cli --frames $frames --weights $weights
& $py publish.py
py -3.12 demo.py
& $py check_bundle.py
```

`check_bundle.py`만 실행하면 원본과 추가 패키지 없이도 공개 데이터 간 관계, 내부 링크, 화면과 지표의 일치 여부를 검사할 수 있다.

`publish.py`는 미리 정한 집계 파일 목록에서만 내보낸다. `demo.py`는 별도로 설치된 Python Playwright와 Edge, FFmpeg를 사용해 집계 화면만 촬영하고 6개 탭과 날짜 버튼을 검사한다. 게시 없이 화면만 검사할 때는 `py -3.12 demo.py --check`를 쓴다. `field-private.mp4`, `parking-private.mp4`, 상세 검출·위치·주석 파일은 해당 연구 PC에서만 확인한다. 실제 시설의 관측 범위가 확인되기 전에는 운영에 적용하지 않는다.
