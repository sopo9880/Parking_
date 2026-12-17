# SR01 · 두 시점에서 차량 위치를 비교하는 연구 코드

[요약](../reports/reveal-detector/README.md) · [실패 분석](../reports/reveal-detector/validation.md) · [전체 표](../reports/reveal-detector/tables.md) · [설계](PROTOCOL_ko.md) · [판정 규칙](MEASUREMENT_ko.md) · [후속 X](EXCHANGE_ko.md) · [합성 대조 N](NULL_ko.md)

이 디렉터리는 운영 프로그램에 연결하지 않는다. 원본 사진과 차량 ID를 게시하지 않으므로 **공개 집계 검산**과 **각 사진에서 추론을 다시 수행하는 절차**를 구분한다. 공개 결과 파일은 [여기](../reports/reveal-detector/README.md)에 있다.

## 1. 원본이나 GPU 없이 확인하기

저장소 전체를 해당 연구 커밋으로 받아 이 디렉터리에서 실행한다. Windows PowerShell 예시다. Python 3.12 표준 라이브러리로 첫 두 줄을 실행할 수 있다. 읽기 전용 검증 시에도 `-O`는 사용하지 않는다.

```powershell
python -B check_bundle.py
python -B tables.py
# NumPy가 설치된 경우: 본편과 후속의 날짜별 재표집 계산을 재현한다.
python -B check_bundle.py --math
```

- `check_bundle.py`는 파일 목록과 SHA-256, 코드와 설정의 연결, 학습·분할·개발 문턱, 날짜·카메라 합계, 본편·후속 판정, 오류 분해, 변형 대조, 연구 PC와 시연 집계, 링크, 표와 HTML을 확인한다. `--math`에서만 NumPy가 필요하다.
- 체크섬 목록은 `parking_reality_view`를 기준으로 두 연구 폴더의 파일을 가리키며 목록 자체는 제외한다. 유통된 파일의 이상을 검사할 때 `--write`를 사용하지 않는다. 목록을 새로 만드는 기능은 공개할 파일을 검토한 작성자용이다. 위 검사는 개별 영상이나 가중치가 옳음을 보증하지 않는다.
- [HTML](../reports/reveal-detector/index.html)은 내려받은 뒤 브라우저로 연다. 완전히 오프라인으로 동작한다. 탭이나 좌우 화살표로 장면을 바꾸고, 각 버튼으로 조건을 비교한다. 첫 화면과 가림 시험에서 슬라이더를 움직일 수 있다. [MP4](../reports/reveal-detector/SR01.mp4)는 이 화면을 이용한 무음 설명 영상이다.

## 2. 코드·브라우저 회귀 검사

연구용 Python에는 아래 3절의 수치·모델 패키지, 화면용 Python에는 Playwright와 로컬 Microsoft Edge가 필요하다. `ffmpeg`와 `ffprobe`는 경로에 있어야 한다. 테스트 입력은 합성한 배열과 도형이며 실제 사진이 필요 없다. 지정하는 임시 폴더는 Git 바깥에 둔다.

```powershell
$env:SR_STORE = Join-Path $env:LOCALAPPDATA 'SR01-reproduction'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$py = 'D:\ResearchEnv\Scripts\python.exe'  # 예시. 준비된 연구용 Python을 지정
& $py -B -m unittest -q test_sr test_score test_stream test_exchange test_failure test_nuisance
python -B test_inspector.py
python -B render.py
```

회귀 59건은 기하 대응·동점, 영역과 잘못된 ID, 같은 시점 반복, 시간순·카메라별 상태와 초기화, 양 끝 동시 적중, 교체 오류 분해와 합성 대조를 다룬다. `test_inspector.py`는 사진 1·2장, 잘못된 지문과 범위 밖 좌표, 껐다 켜기·초기화를 3개 화면 크기에서 확인한다. `render.py`는 6개 화면 크기 × 32개 조건을 조작하고 외부 요청, 내용 넘침, 잘못된 수치와 이동을 검사한다. MP4 전체 디코딩만 확인하려면 `python -B render.py --video-only`를 쓴다.

표와 시연을 직접 고치고 생성할 때에만 별도 복사본에서 `python -B tables.py --write`, `python -B render.py --render`를 쓴다. 후자는 집계와 합성 SVG만 화면에 표시한다. 브라우저·폰트·영상 인코더의 차이로 그림과 영상 바이트가 달라질 수 있다. 실제 사진을 입력받는 검수대는 이 녹화에 절대 쓰지 않는다.

## 3. 원본을 보유한 환경에서 재현하기

**필수 조건.** 실험 장치와 버전은 [test-config.json](../reports/reveal-detector/test-config.json)에 있다. 이 실행은 Python 3.12.10, PyTorch 2.11.0+cu128, CUDA 12.8, NumPy 2.5.2, SciPy 1.18.1, OpenCV 5.0.0, Ultralytics 8.4.191(`quantize=16` 지원), RTX 5060 Ti였다. CUDA와 BF16이 필요하다. 학습 직전 빈 GPU 메모리는 약 6.9GiB 이상이어야 한다. 기존 검출기에서 불러오는 의존성도 갖춰야 한다. 애플리케이션의 패키지나 원래 체크포인트는 교체하지 않는다.

| 환경 변수 | 내용 |
| :--- | :--- |
| `SR_STORE` | 이번 재현의 새 비공개 폴더. Git 작업 트리 안을 허용하지 않는다. |
| `PARKING_METAPKLOT` | PKLot·CNRPark-EXT 원본 이미지 트리와 `annotations/original/cars`의 tar.xz가 있는 루트. 묶음 12개의 SHA-256은 [split.json](../reports/reveal-detector/split.json)에 있다. |
| `PARKING_DETECTOR` | [이전 검출기](../parking_detector/README.md)의 비공개 재현 폴더. `training/I/weights.pt`와 `training/I/result.json`을 확인한다. |
| `SR_SLOT`, `PARKING_V8M` | 각각 기존 모델이 있는 디렉터리와 그 아래 `yolov8m.pt`의 전체 경로다. 두 값이 같은 파일을 가리켜야 한다. |
| `SR_SEG` | VM01의 `yolo26m-seg.pt`. 본편 H 대조와 합성 가림 실행에 필요하다. |

원본 데이터는 [MetaPKLot 배포본](https://github.com/DSBD-Research/MetaPKLot-Dataset/tree/9218800c4eb2b7c1b17b51c8cdb07ad51686f8a2)을 사용했다. 로컬의 자료와 모델에 대해 합법적인 접근 권한이 있는 경우만 아래 절차를 쓴다. 모든 파일을 미리 준비한다. 추론 코드는 Python 소켓의 외부 연결을 차단하며 임의 다운로드를 하지 않는다. 해시로 고정한 신뢰 가능한 모델만 연다.

기존 I가 없으면 선행 [주차장 검출기 재현 절차](../parking_detector/README.md)와 [크기별 학습 설계](../parking_detector/SCALE_ko.md)를 먼저 검토한다. 이 연구에 사용한 I의 지문은 `b4c66de2…abc63`이다. 전체 해시와 훈련 결과 JSON의 해시는 [common.py](common.py)에 있다. **학습 레시피가 같다는 이유만으로 체크포인트가 같은 것은 아니다.** 하드웨어와 연산 차이로 기존 지문이 다르면 이 판본은 중단한다. 다른 체크포인트를 쓰려면 새 연구로 구분해 사전에 새 지문을 정해야 한다. 공개 코드만으로 원래 비공개 실행을 그대로 복제할 수는 없다.

### 단계별 순서

2절의 설정에 이어 로컬 자료 위치를 지정한다. 다음 명령은 시연 검산이 아니라 **새 학습·추론**이다. 이미 봉인된 캐시에 다른 조건을 섞지 않는다. 기존 작업을 검증하려면 다음 절의 읽기 전용 확인부터 한다.

```powershell
$env:SR_SLOT = 'D:\ParkingInputs'
$env:PARKING_V8M = Join-Path $env:SR_SLOT 'yolov8m.pt'
$env:SR_SEG = Join-Path $env:SR_SLOT 'yolo26m-seg.pt'
$env:PARKING_METAPKLOT = 'D:\Data\MetaPKLot'
$env:PARKING_DETECTOR = 'D:\ResearchRuns\ParkingDetectorQuality'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'

function Step { & $py -B @args; if ($LASTEXITCODE) { throw "SR01 step failed: $args" } }
Step inputs.py split
Step inputs.py train
Step fit.py
Step predict.py dev
Step inputs.py dev
Step calibrate.py
Step predict.py test
Step predict.py test --verify
Step score.py
Step audit.py
Step exchange.py predict
Step exchange.py score
Step failure.py
Step nuisance.py
```

- `inputs.py split`는 원본 파일과 디코딩한 사진의 중복, 같은 카메라·날짜와 간격을 확인한다. 목록과 원 주석은 연구 폴더 밖으로 복사하지 않는다. `fit.py`는 S·T별로 완료한 학습 횟수와 난수·초기화·특징 지문을 확인한다. 같은 설정의 체크포인트로만 이어서 학습한다.
- `predict.py`는 한 쌍 단위로 저장하고 이미 있는 예측은 건너뛴다. 이 때문에 단순 재실행은 원본으로부터의 독립 재예측이 아니다. `--verify`는 저장 순서와 입력 지문, 코드, 결과 지문을 다시 대조한다. `score.py`는 봉인을 확인한 뒤 시험용 주석을 읽는다. `audit.py`는 원문에서 다른 방식으로 주석을 추출하고 별도 그래프로 면적과 최대 일대일 적중 수를 확인한다.
- X의 `predict`는 본편과 겹치지 않는 날짜에서 기존 문턱·모델로 예측을 먼저 고정한다. `score`는 정답으로 양쪽 끝을 동시에 확인한다. `failure.py`는 교체 오경보·미탐 분해다. `nuisance.py`는 사후에 추가한 동일 사진 통제 시험이다. 재현할 때 이 순서를 자동으로 실행해도 후속 가설이 본편을 본 뒤 정해졌다는 사실은 바뀌지 않는다.
- 결과는 `SR_STORE` 아래에 저장하며, 후속은 `exchange` 하위 폴더다. 게시본의 `x-config.json`과 `x-seal.json`은 각각 이 폴더의 `config.json`과 `seal.json`, `exchange.json`은 `summary.json`에 대응한다. 개인별 기록을 포함할 수 있는 폴더를 통째로 Git에 올리지 않는다.

### 저장 결과 확인과 현장 비용

```powershell
& $py -B predict.py dev --verify
& $py -B predict.py test --verify
```

기존 실제 3패널의 비공개 자료와 동일한 `site-private.json`, `site-private.bin`을 보유할 때만 `& $py -B stream.py --benchmark`를 사용한다. 이 단계는 공개 자료와 독립적이다. 기존 비용 측정이 있으면 지문을 확인한 후 재사용한다. 비공개 자료가 없는 곳은 이 단계를 건너뛴다. 공개 집계의 세 화면 지연을 새 장치의 성능이라고 해석하지 않는다.

## 4. 로컬 검수대

본편의 I와 T가 준비되면 주차면·초기 대수·정답이나 현장 캐시 없이 직접 비교할 수 있다. 동일한 고정 카메라에서 간격 31분 이내인 사진 두 장을 바른 순서로 제공한다. 이 수동 명령은 실제 시각 또는 카메라 신원을 판독하지 않는다. 현재 사진만 넘겨도 된다. 결과 이름은 항상 새로 지정한다.

```powershell
& $py -B stream.py --previous 'D:\Private\before.jpg' --current 'D:\Private\now.jpg' --output "$env:SR_STORE\review-01.json"
```

로컬의 [inspect_local.html](inspect_local.html)을 최신 Edge로 열고 사진과 그 JSON을 함께 선택한다. 원본의 SHA-256·해상도와 좌표 범위를 확인한 뒤 이전 화면에는 소실, 현재에는 등장·추가 위치를 각각 표시한다. 체크박스로 관측과 추정을 분리할 수 있다. 사진을 한 장만 쓰면 직전 상태가 없어 변화는 빈 값이다. 새로 고침하거나 **비우기**를 누르면 브라우저에서 해제한다. 디스크에 남은 JSON도 민감한 좌표를 포함하므로 외부로 보내지 않는다. 검수대는 기본 T와 A의 시각화이며 후속 X의 교체 확정 또는 실제 ID 추적 기능이 아니다.
