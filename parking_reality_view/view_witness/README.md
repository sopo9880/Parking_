# 다른 화면으로 놓친 차량을 찾는 실험 재현

[연구 결론](../reports/view-witness/README.md) · [수치와 조건](../reports/view-witness/validation.md) · [연구 일지](../reports/view-witness/journal.md) · [집계 화면](../reports/view-witness/index.html)

독립 브랜치 `research/parking-view-witness`의 기준은 `aac16241610f88d645df712fce2b07abb002b0e7`이다. 차량 수를 계산하려고 초기 차량 수를 받거나 수동 주차면을 만들 필요가 없다. 세 화면 사이에서 같은 장소라고 판단할 관계가 없으면 다른 화면을 근거로 차량을 추가할 수 없다. 화면별 관측과 보조 표시는 유지한다. 운영 교체는 보류했다.

## 1. 저장소만으로 확인

공개 HTML은 내려받아 브라우저에서 여는 단일 파일이다. 좌우 화살표로 탭을 바꾸고 항목을 선택하면 주소 끝에 선택 상태가 남는다. [영상](../reports/view-witness/comparison.mp4)은 집계 화면만 녹화했다. 전체 저장소를 내려받은 뒤 아래 명령은 원본·주석·가중치가 없어도 실행된다. 첫 명령은 저장소 루트 기준이다. Python 최적화 옵션은 사용하지 않는다.

```powershell
Set-Location parking_reality_view/view_witness
py -3.12 check_bundle.py
```

[검산기](check_bundle.py)는 표준 라이브러리만 사용한다. 추론과 채점 코드의 해시, 전체 결과 간 관계, 집계 산술, 세 화면 누락과 잘못된 결합의 분해, 이론상 한계, CSV 6개와 HTML의 재생성 일치, 그래프와 영상의 기본 구조, 로컬 링크, SHA-256 목록을 검사한다. 원자료에서 추론한 값을 새로 생성하지 않는다. 텍스트 파일은 Git 줄바꿈 차이를 제외해 해시를 비교한다.

아래 단위 시험에는 NumPy, SciPy, OpenCV와 psutil이 필요하다. 브라우저 검사는 Playwright가 설치된 Python 3.12와 로컬 Edge를 사용한다.

```powershell
$py = "$env:USERPROFILE/OneDrive/Desktop/parking_slot_engine/user_data/autonomous_research/venv/Scripts/python.exe"
$env:OPENBLAS_NUM_THREADS = 1
$env:OMP_NUM_THREADS = 2
$env:HF_HUB_OFFLINE = 1
$env:YOLO_OFFLINE = "true"
& $py -m unittest discover
py -3.12 demo.py --check
```

## 2. 세 화면을 한 번에 입력하는 함수

[witness.py](witness.py)의 `observe_three(positions, links, main, auxiliary, minutes, training_hits)`는 검출이 완료된 세 화면 **한 묶음**을 처리한다. 세 화면이 모두 도착한 뒤에만 실행한다.

- `positions`는 화면 키별 [자동 반복 위치](../clock_geometry/parking_infer.py) 목록이다. 위치는 정규화된 `[x1,y1,x2,y2]` 상자다. `training_hits`는 같은 순서의 초기 기간 배정 횟수이며 대조군 E에만 쓰인다. [현장용 자동 초기화](../overlap_evidence/observe_three.py)는 첫 5분의 2 FPS 검출로 위치를 만든다.
- `links`는 [이전 위치 관계 모듈](../clock_geometry/parking_groups.py)이 채택한 `((화면, 위치 인덱스), (다른 화면, 위치 인덱스))` 목록이다. 현장처럼 확인된 관계가 없으면 빈 목록을 사용한다. 자동 위치는 0부터 시작한다. 세 대를 연결할 때 모든 쌍의 직접 관계가 필요하다. 카메라 간 수동 대응이나 실제 차량 ID를 받지 않는다.
- `main`과 `auxiliary`는 같은 촬영 시각에 영상 크기만 달리해서 얻은 검출 목록이다. 각 화면별로 정규화한 xyxy를 사용한다. `minutes`는 같은 날짜의 자정부터 지난 정수 분이다. 최대 시차는 5분이다. 같은 모니터 프레임의 세 화면도 실제 센서 시각이 같다는 보장은 없다. 화면 하나가 빠지면 오류로 거부한다. 실제로 처리해 차량을 찾지 못했을 때만 빈 검출 목록을 쓴다.
- `frames`에는 화면별 기본 및 추가 배정, `supplemental`에는 정책별 추가 후보, `group_counts`에는 직접 검출을 반복 위치에 배정한 뒤 서로 연결된 관측 묶음 수가 남는다. 이 값은 미배정 상자까지 포함한 현장 차량 상자 수와 다르다. `identity`, `unique_cars`, `facility_total`은 모두 `None`이다. 마지막 분을 기다리는 조건과 나중 분을 배제하는 조건을 섞지 않는다.
- [실행 예제](test_three_views.py)는 같은 위치가 세 화면에 나타날 때 한 번만 세는지, 서로 다른 위치를 잘못 합치는 조합을 거부하는지 등을 시험한다. [일괄 결과와의 재생 대조](replay.py)는 현장 94묶음과 공개 4,572묶음 × 입력·연결 조건 4개에서 실제 입력과 이후 봉인된 출력이 일치하는지 확인한다. 이는 정확도와 별개의 동작 검사다.

## 3. 원래 자료로 재현할 때

승인된 연구 PC에서만 수행한다. 현장 자료를 복제하거나 전송하지 않는다. 프로그램이 다른 경로나 바뀐 입력을 거부할 때는 해시를 강제로 바꾸지 않는다. Windows Python 3.12.10, NumPy 2.5.2, SciPy 1.18.1, OpenCV 5.0.0, psutil 7.2.2, Ultralytics 8.4.191, Torch 2.11.0+cu128, CUDA 하드웨어 디코딩을 지원하는 FFmpeg와 ffprobe를 사용했다.

1. [기존 다일 사진과 검출](../clock_geometry/README.md)의 `CLOCK_GEOMETRY` 폴더가 필요하다. 기본은 `%LOCALAPPDATA%/ParkingClockGeometry`이다. [입력 목록](predict.py)의 5개 보관본은 원본과 축소 검출, 자동 위치, 두 연결 버전이다. 각각의 해시를 기존 보고서와 대조한다. 공식 점유 CSV와 패치 자료는 같은 폴더 아래 `public-cnr`에 있다. MetaPKLot은 [고정 버전](https://github.com/DSBD-Research/MetaPKLot-Dataset/tree/9218800c4eb2b7c1b17b51c8cdb07ad51686f8a2)의 `annotations` 상위 폴더를 `grade.py --meta`로 지정할 수 있다. 기본값은 연구 PC의 `user_data/datasets/metapklot_cnr/upstream_full`이다. 현재 실험은 기존 로컬 자료만 읽는다.
2. [기존 현대 자료 준비](../overlap_evidence/README.md)의 `OVERLAP_EVIDENCE`와 `CLOCK_GEOMETRY`를 재사용한다. 고정된 시각표, 원본 PTS, 자동 모니터 격자, 2·5 FPS 상자, 자동 위치, 기존 평가 프레임의 시각을 확인한다. 녹화 경로는 `CLOCK_VIDEO`, 보유 중인 가중치는 `PARKING_WEIGHTS`로 지정할 수 있다. [현장 실행](site_run.py)은 평가용 위치나 수량을 열지 않는다. 평가 표본에는 봉인된 프레임 키만 쓴다.
3. [현장 채점](site_score.py) 단계에는 루트의 역사 CSV와 보관 전사본, 연구 55·75·82·83 자료, 기존 두 정책 검증 결과가 필요하다. 이전 자료의 [시각 정의](../overlap_evidence/schedule.py)와 [평가 좌표](../overlap_evidence/points.py)를 그대로 따른다. `PARKING_ARCHIVE`가 과거 평가 경로다. 검증 프로그램 SQLite는 열지 않는다.
4. [로컬 재생](local_page.py)에는 `%LOCALAPPDATA%/ParkingHumanValidation/media`의 기존 세 패널 MP4와 회색조 보관본이 필요하다. 개인용 HTML은 실제 장면을 내장한다. 로컬 브라우저에서 시각, 다음 보조 표시, 기본 및 추가 상자, 확대와 전후 관측을 확인할 수 있다. **이 파일을 게시하거나 전송하지 않는다.**

아래는 위의 환경 변수를 설정한 뒤 같은 디렉터리에서 실행한다. 출력은 저장소 바깥의 **새 폴더**로 지정한다. 실행별 시각 및 메모리 측정치는 달라질 수 있다.

```powershell
$env:PARKING_WITNESS = Join-Path $env:LOCALAPPDATA ("ParkingViewWitness-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
function Invoke-WitnessExperiment {
    param([string]$ScriptName)
    & $py "$ScriptName.py"
    if ($LASTEXITCODE -ne 0) { throw "$ScriptName failed" }
}
Invoke-WitnessExperiment predict
Invoke-WitnessExperiment grade
Invoke-WitnessExperiment site_run
Invoke-WitnessExperiment site_score
Invoke-WitnessExperiment site_control
Invoke-WitnessExperiment countercheck
Invoke-WitnessExperiment place_control
Invoke-WitnessExperiment partition_check
Invoke-WitnessExperiment limits
Invoke-WitnessExperiment replay
Invoke-WitnessExperiment local_page
py -3.12 local_check.py
```

출력 파일이 이미 있으면 해당 단계를 덮어쓰지 않고 중단한다. 중단 후 `PARKING_WITNESS`를 같은 디렉터리로 다시 설정한 뒤 성공한 단계 다음부터 진행한다. 추론 파일은 `frozen-private.json`과 `panels-private.json`이며 각각 `seal.json`, `panels-seal.json`이 있어야 채점한다. 자료가 완성되지 않았으면 새 디렉터리에서 다시 실행한다.

## 4. 익명 집계 화면 생성

독립 브랜치의 별도 사본에서만 아래 명령으로 공개 산출물을 다시 만들 수 있다. 영상과 전체 관측을 복사하지 않는다. `publish.py`는 로컬 집계 목록만 명시적으로 읽고 봉인 파일과 관련 프로그램 해시를 검사한다. `demo.py`는 집계 전용 HTML의 화면을 로컬 브라우저에서 열고 FFmpeg로 영상화한 뒤 전체를 다시 디코딩한다. 네트워크 요청은 금지한다. 기존 게시본의 무결성만 검사하려면 1절의 검산 명령만 사용한다.

```powershell
py -3.12 publish.py
py -3.12 make_page.py
py -3.12 demo.py
py -3.12 -c "from check_bundle import *; (ROOT/'sha256sums.txt').write_bytes(manifest(read(ROOT/'metrics.json')).encode())"
py -3.12 check_bundle.py
```

현장 녹화, 저해상도 파생 영상, 원시 상자, 자동 위치·쌍의 좌표, 개별 검수 결과는 공개 파일에 없다. 검출 모델과 원자료 라이선스는 [자료 출처](../reports/view-witness/journal.md)에 정리했다.
