# 세 화면의 위치 중복 검증 코드

[현장 결론](../reports/blind-layout/README.md) · [검증 자료별 결과](../reports/blind-layout/validation.md) · [연구 진행 기록](JOURNAL_ko.md) · [표와 그림](../reports/blind-layout)

기준은 `333b04b866d6fb4e619439974498ad148fec682a`다. 위치 추론, 평가용 주석 읽기, 공식 점유 수 대조와 공개 보고서를 분리했다. 화면에서 현재 검출과 반복 위치의 관계를 보여 주고 자료가 충분할 때만 화면 간 위치를 연결한다. 차량 ID나 시설 전체 수를 확정하지 않는다. 검증 원장과 운영 카운터를 건드리는 명령은 없다.

## 1. 원본 없이 결과 확인

저장소 루트에서 다음 명령을 실행한다. 검사에는 Python 3.12 표준 라이브러리만 사용한다. 집계값의 관계와 네 가지 CSV 표, HTML에 들어간 수치, 파일 구성, 상대 링크를 검증한다. 원본 영상 재검출이나 개별 관측의 재채점은 포함하지 않는다.

```powershell
Set-Location parking_reality_view/blind_layout
py -3.12 check_bundle.py
```

[브라우저 비교 화면](../reports/blind-layout/index.html)은 내려받아 파일로 열 수 있다. 탭과 방향키로 이동한다. 조건은 URL의 # 뒤에 보존한다. 단위 시험 32개는 아래 연구 환경에서 사진·사람 기록 없이 실행할 수 있다.

```powershell
$py = "$env:USERPROFILE/OneDrive/Desktop/parking_slot_engine/user_data/autonomous_research/venv/Scripts/python.exe"
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_OFFLINE = '1'
$env:YOLO_OFFLINE = 'true'
& $py -m unittest discover
```

실행 환경은 Windows, Python 3.12.10, NumPy 2.5.2, SciPy 1.18.1, OpenCV 5.0.0, psutil 7.2.2다. 공개 JSON 다운로드에는 requests 2.34.2를 썼다. 기존 검출을 사용하고 새로 학습하지 않았다. GPU 검출 성능은 [이전 단계](../reports/clock-geometry/README.md)에 있다. 이 연구의 CPU 처리 시간에 포함하지 않는다.

## 2. 다른 세 카메라의 상자를 입력하는 경로

[extend.py](extend.py)는 세 카메라의 이름을 임의의 양의 정수로 일관되게 표현한 JSONL을 읽는다. 날짜는 YYYY-MM-DD, 시각은 같은 기준의 자정 이후 정수 분이다. 한 카메라당 한 분에 대표 관측 하나를 넣는다. 날짜를 임의로 늘리지 않는다. 아래 숫자는 형식만 설명한다.

```json
{"cam":1,"day":"2025-01-01","minute":600,"boxes":[[0.32,0.43,0.51,0.68]]}
{"cam":2,"day":"2025-01-01","minute":600,"boxes":[]}
{"cam":3,"day":"2025-01-01","minute":600,"boxes":[[0.14,0.16,0.43,0.56]]}
```

`boxes`는 0~1로 정규화한 좌상단과 우하단 x, y다. 빈 배열은 실제 관측에서 차량 검출이 0건일 때만 사용한다. 카메라가 없으면 빈 관측을 만들어 채우지 않는다. 네 수 뒤에 신뢰도·클래스가 더 있어도 입력할 수 있다. 같은 조건으로 선별한 차량 상자만 받는다. 점유·주차면 번호 등 별도 필드는 거부한다.

```powershell
$lab = Join-Path $env:LOCALAPPDATA 'ThreeCameraTrial'
& $py extend.py initialize --jsonl "$lab/history.jsonl" --out "$lab/model.json"
& $py extend.py now --model "$lab/model.json" --jsonl "$lab/current.jsonl" --out "$lab/now.json"
```

- 최초 공통 15일을 초기화에 사용한다. 같은 시간대에 반복 관측이 충분해야 한다. 고정 사진 입력은 [기존 상자 생성기](../clock_geometry/README.md)를 참고한다. 초기화 이후 다른 날의 세 화면을 한 장씩 제공한다. 초기화 날짜를 재입력하면 거부한다. 서로 5분보다 멀면 보류한다. 이는 정차 위치 관계 실험의 간격이다. 움직이는 차량이나 실시간 동기화를 보장하지 않는다.
- CLI는 카메라 순서 여섯 대조의 공통 부분을 기본으로 사용하고 하단 중앙·단일 평면 검사를 추가한다. 보고서 주 비교는 기존 보관본의 표준 15일 기준이다. Python의 `build(rows, baseline='ordinary', method='bottom_plane')`을 쓰면 표준 기준으로 계산한다. `snapshot(bundle, rows)`은 기준과 보완 두 출력을 함께 준다.
- `original`과 `updated`의 `active_locations`는 각 화면의 검출과 자동 위치 인덱스, `active_links`는 위치 사이의 가설이다. `candidate_location_count`는 반복 위치 관측 집계이며 `unmatched_boxes`는 미배정 관측이다. `insufficient_dates` 또는 `asynchronous`이면 보완 수량을 생성하지 않는다. `unique_vehicles`, `physical_xy`, `facility_total`은 항상 null이다.
- CLI는 Git 내부나 기존 출력 파일을 대상으로 쓰지 않는다. 입력 시각은 신뢰 가능한 메타데이터여야 한다. 여러 날 사이에 시야가 변하면 고정 위치 가정이 무너진다. 단일 녹화의 초 단위 관측은 [2 FPS 위치 도구](../overlap_evidence/README.md)를 유지한다.

## 3. 가상 시야 비교를 따로 재현

저장소 외부의 새 폴더를 권한다. `PARKING_BLIND_LAYOUT` 기본값은 `%LOCALAPPDATA%/ParkingBlindLayout`이다. 첫 단계에서 공개 주석과 설명 파일만 내려받는다. 현장 파일 경로와 영상은 전송되지 않는다.

```powershell
$env:PARKING_BLIND_LAYOUT = Join-Path $env:LOCALAPPDATA ('ParkingBlindReplay-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
function Invoke-LayoutResearchStep {
    param([string]$Name, [string[]]$Options = @())
    & $py "$Name.py" @Options
    if ($LASTEXITCODE -ne 0) { throw "$Name failed" }
}
Invoke-LayoutResearchStep fetch
Invoke-LayoutResearchStep make_views
Invoke-LayoutResearchStep fit_only
Invoke-LayoutResearchStep measure
Invoke-LayoutResearchStep oracle
Invoke-LayoutResearchStep offsets
```

[데이터 출처와 이용 범위](../reports/blind-layout/validation.md)를 지킨다. `fetch.py`는 고정된 레코드와 파일명, 크기, 체크섬을 검사한다. `source.json`과 `public-dlp`를 이미 보관했다면 전용 폴더에 준비하고 fetch를 생략할 수 있다. `make_views.py`는 익명 입력과 평가 파일을 분리한다. `fit_only.py`는 익명 입력 하나만 사용한다. 그 뒤에 검사 및 채점한다. 출력과 평가 파일의 SHA-256을 확인하며 코드 해시는 줄바꿈을 LF로 정규화한다.

## 4. 연구 PC 보관본으로 재현하기

[검출 보관본과 세 대 시간 변화](../clock_geometry/README.md), [첫 5분 자동 위치](../overlap_evidence/README.md)가 필요하다. `CLOCK_GEOMETRY`와 `OVERLAP_EVIDENCE`의 기본값은 각각 `%LOCALAPPDATA%/ParkingClockGeometry`, `%LOCALAPPDATA%/ParkingOverlapEvidence`다. 이전 보고서의 SHA-256과 일치하는 보관본만 사용한다. 원본 영상과 비공개 파일은 저장소에 없다. 새 자료에는 2번 경로가 있다.

```powershell
Invoke-LayoutResearchStep field_fit
Invoke-LayoutResearchStep field_score
Invoke-LayoutResearchStep temporal_fit
Invoke-LayoutResearchStep temporal_score
Invoke-LayoutResearchStep count_trial
Invoke-LayoutResearchStep count_score
Invoke-LayoutResearchStep verify_layout
Invoke-LayoutResearchStep probe
$meta = "$env:USERPROFILE/OneDrive/Desktop/parking_slot_engine/user_data/datasets/metapklot_cnr/upstream_full"
Invoke-LayoutResearchStep instance_pairs -Options @('--meta', $meta)
Invoke-LayoutResearchStep field_change
Invoke-LayoutResearchStep field_control
Invoke-LayoutResearchStep test_resample
```

- `field_fit`은 현대와 CNR 위치를 각각 대조한다. `temporal_fit`은 15일 자동 대응의 가림 검사를 수행한다. 두 단계 모두 평가 전 봉인한다. `count_trial`은 네 입력의 모든 세 대 구성을 검산하고 사진별 출력을 먼저 저장한다. `count_score`에서 공식 번호와 대조한다.
- `verify_layout`은 다른 방식으로 연결 요소를 재구성하고 수량 오차 분해와 사진 중복을 다시 계산한다. `probe`는 상자 API, 모델 저장 후 재생 및 CLI를 검증한다. `instance_pairs`는 [MetaPKLot 차량 주석](https://github.com/DSBD-Research/MetaPKLot-Dataset/tree/9218800c4eb2b7c1b17b51c8cdb07ad51686f8a2)으로 양쪽 차량 상자를 대조한다.
- `field_change`와 `field_control`은 현대 자동 위치와 기존 검출만으로 재현한다. `test_resample.py`를 직접 실행하면 정수 창 합계로 실자료를 재검산한다. 단위 시험에서는 이 비공개 입력을 읽지 않는다.

## 5. 공개 산출물 재생성

검증용 별도 체크아웃에서 전체 재현 후 실행한다. 아래 명령은 이번 연구 보고 폴더의 지표와 화면을 새 결과로 교체한다. 소요 시간과 메모리는 장비에 따라 달라진다.

```powershell
Invoke-LayoutResearchStep publish
Invoke-LayoutResearchStep make_page
py -3.12 demo.py
py -3.12 check_bundle.py
```

`publish.py`는 허용한 집계 JSON만 넣어 표를 만든다. `make_page.py`는 인터넷 접속 없이 HTML 하나를 만든다. `demo.py`는 Playwright를 설치한 Python과 Edge, FFmpeg, ffprobe를 사용한다. 기존 화면만 시험할 때는 `py -3.12 demo.py --check`를 쓴다. 시연 영상은 실제 선택 순으로 집계 화면 10개를 보여 준다. 선택한 탭과 측정 숫자가 일치할 때만 캡처한다.
