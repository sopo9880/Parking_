# LE01 · 로컬 실행과 검산

[결론 및 시연](../reports/link-evidence/README.md) · [검증 범위](../reports/link-evidence/validation.md) · [작업 이력](../reports/link-evidence/journal.md)

이 폴더는 운영 앱에 연결되지 않는다. 위치를 뒷받침하는 단서와 미확인을 반환하며 기존 검출을 삭제하지 않는다. 재학습이 필요 없는 공개 검산, 비공개 입력을 가진 환경에서만 가능한 실험 재현을 분리했다.

## 1. 깨끗한 체크아웃에서 검산

저장소 전체를 체크아웃한다. 아래 명령은 저장소 루트에서 시작한다. Python 3.12 이상을 권장하며 `-O`로 검사를 끄지 않는다.

```powershell
Set-Location parking_reality_view/link_evidence
python -B check_bundle.py
```

표준 라이브러리만 있으면 된다. 현재 두 연구 폴더의 파일 범위와 지문, 선행 자료 지문 참조, 제안·적중·기회 분해, 카메라와 날짜 합계, 문턱과 판정, 생성한 표와 HTML, 시연 기록을 확인한다. [sha256sums.txt](../reports/link-evidence/sha256sums.txt)의 기준 디렉터리는 `parking_reality_view`이고 목록 자체만 제외했다. `--write`는 파일 구성을 검토한 제작자만 새 판본을 만들 때 쓴다. 받은 자료의 검산에서는 사용하지 않는다.

```powershell
# NumPy가 있으면 X의 차이, 위험 분석과 전이의 날짜 재표집까지 반복한다.
python -B check_bundle.py --math

# 연구 환경에서 가중치·사진·GPU 없이 실행할 수 있는 합성 단위 검사
python -B -m unittest -q test_le test_adapter
```

단위 검사에는 NumPy·SciPy·OpenCV·PyTorch와 선행 [SR01](../reveal_detector/README.md) 코드가 필요하다. 별도 확인은 `python -B stats_le.py`, `python -B risk_le.py`, `python -B tables_le.py`로 할 수 있다. 이 검사는 공개 수치가 서로 일치한다는 뜻이다. 비공개 원본을 재판독하거나 실제 차량의 신원과 현장 성능을 증명하지 않는다.

## 2. 시연

- [index.html](../reports/link-evidence/index.html)은 단일 오프라인 파일이다. 브라우저로 직접 연다. 장면은 메뉴 또는 좌우 화살표로 바꾼다. 첫 화면에서 슬라이더에 초점을 두면 화살표는 합성 장면만 움직인다.
- [LE01.mp4](../reports/link-evidence/LE01.mp4)는 2분 23초 무음 설명 영상이다. FFmpeg·FFprobe가 설치되어 있다면 `python -B exhibit.py --mode decode`로 전체를 디코딩한다.
- 아래의 `verify`는 Python Playwright, 설치된 Microsoft Edge, FFmpeg·FFprobe와 한글 글꼴이 필요하다. 화면 검사를 위한 이미지가 지정된 로컬 작업 폴더에만 남는다. 6개 크기의 162개 조합을 시험하고 현재 영상 전체를 디코딩한다. `render`는 HTML·영상·표지·표시 기록을 다시 쓰는 제작자용 명령이다. 브라우저·인코더·글꼴에 따라 영상 해시는 바뀔 수 있다.

```powershell
$env:LE_STORE = Join-Path $env:LOCALAPPDATA 'LE01-display-check'
python -B exhibit.py --mode verify
```

## 3. 실행에 필요한 비공개 자료

학습과 모델 추론에는 CUDA가 필요하다. 실측 환경은 [x-seal.json](../reports/link-evidence/x-seal.json)의 `env`에 있다. Python 3.12.10, NumPy 2.5.2, SciPy 1.18.1, OpenCV 5.0.0, PyTorch 2.11.0+cu128, CUDA 12.8, Ultralytics 8.4.191, GeForce RTX 5060 Ti를 사용했다. 입력과 모델은 이용 권한이 있고 지문을 신뢰하는 로컬 파일만 사용한다. 모델 실행 경로는 Python 소켓 연결을 차단하고 자동 설치와 다운로드를 끈다. 개인 영상과 출력 파일을 Git에 넣지 않는다.

| 환경 변수 | 필수 내용 |
| :-- | :-- |
| `LE_STORE` | 기존 입력과 분리한 새 비공개 폴더. 다른 작업의 저장 경로나 Git 내부는 허용하지 않는다. |
| `LE_INPUT` | SR01의 기존 비공개 저장본. `roster-private.json`, 학습·개발·본편의 `*-labels-private.json`, `dev`·`test`의 개별 I/H 예측, `exchange/roster-private.json`과 `exchange/pred`의 X 예측. |
| `PARKING_METAPKLOT` | [MetaPKLot 원본 판본](https://github.com/DSBD-Research/MetaPKLot-Dataset/tree/9218800c4eb2b7c1b17b51c8cdb07ad51686f8a2)의 PKLot·CNRPark-EXT 트리와 `annotations/original/cars` 아래 12개 묶음. [목록 지문](../reports/reveal-detector/split.json). |
| `PARKING_DETECTOR` | [기존 검출기](../parking_detector/README.md)의 비공개 저장 폴더. `training/I/weights.pt`와 `training/I/result.json` 필요. |
| `SR_SLOT`, `PARKING_V8M` | 기존 모델 폴더와 그 바로 아래 `yolov8m.pt`의 전체 경로. |
| `SR_SEG`, `VM01_STORE` | 추가 H 대조에서 [VM01](../reports/vehicle-masks/README.md)의 `yolo26m-seg.pt`와 `public` 아래 고정 1,818개 패킷. 현장 기록은 사용하지 않는다. |

고정 지문이 다르면 판본을 섞지 않고 멈춘다. 공개 코드만으로는 선행 비공개 검출 출력과 원 체크포인트를 완전히 복제할 수 없다. 임의로 해시 검사를 끄지 않는다. 하드웨어, 라이브러리, 난수에 따른 훈련 결과 차이와 실행 시간 차이가 있을 수 있다. 재실행의 비공개 파일을 종전 공개 집계 위에 덮어쓰지 않는다.

## 4. 기존 고정 입력이 있는 환경의 실행 순서

경로는 예시다. `LE_INPUT`과 `VM01_STORE`는 보존한 읽기 전용 입력으로 사용한다. `LE_STORE`에는 전체를 통째로 배포해서는 안 되는 중간 결과가 생긴다. 각 단계의 첫 오류에서 중단한다.

```powershell
$env:LE_STORE = 'D:\LE01-new-run'
$env:LE_INPUT = 'D:\SR01-frozen'
$env:VM01_STORE = 'D:\VM01-frozen'
$env:PARKING_METAPKLOT = 'D:\Data\MetaPKLot'
$env:PARKING_DETECTOR = 'D:\Detector-run'
$env:SR_SLOT = 'D:\Models'
$env:PARKING_V8M = Join-Path $env:SR_SLOT 'yolov8m.pt'
$env:SR_SEG = Join-Path $env:SR_SLOT 'yolo26m-seg.pt'
$env:PYTHONUTF8 = '1'
function RunLE { & python -B @args; if ($LASTEXITCODE -ne 0) { throw "LE01: $args" } }

RunLE diagnosis.py
RunLE prepare.py
RunLE warm.py
RunLE learner.py
RunLE run_le.py dev
RunLE run_le.py predict
RunLE run_le.py score
RunLE stats_le.py --write
RunLE witness.py collect
RunLE witness.py score
RunLE transfer_le.py collect
RunLE transfer_le.py score
RunLE audit_le.py
```

- [진단](DIAGNOSIS_ko.md) 후 [본 시험](PROTOCOL_ko.md) 순이다. `prepare.py`는 I가 없는 학습과 추가 자료만 I로 관측한다. `warm.py`는 첫 장의 예열 전후 일치를 확인한다.
- `run_le.py predict`가 평가 예측을 고정한 뒤에 `score`가 주석을 읽는다. `stats_le.py --write`는 저장소가 아니라 `LE_STORE` 안에 이번 실행의 판정을 기록한다. 개발 28건을 다른 날짜로 보충하거나 문턱을 바꾸지 않는다.
- [H](WITNESS_ko.md)와 [전이](TRANSFER_ko.md)는 사후 탐색이다. `audit_le.py`는 저장된 개별 예측과 원문 기록을 별도 방식으로 다시 대조한다. 공개 자료와 파일명은 같아도 비공개 입력의 전체 내용은 공개하지 않는다.

## 5. 위치 재검토 함수 사용

[review_pair.py](review_pair.py)는 본 배포본과 같은 P·S 및 I가 있는 환경에서만 동작한다. `LE_STORE`의 학습·개발 지문과 공개 지문이 일치해야 한다. 사진 두 장을 직접 넣을 때는 주석 묶음이나 수동 주차면이 필요 없다. 같은 고정 카메라·같은 날의 시간순 사진이고 시야가 변하지 않았는지 호출자가 확인한다. `old`와 `now`는 동일 크기 uint8 BGR 배열이다.

```python
from review_pair import prepare, local_pair

engine = prepare()
result = local_pair(old, now, gap_seconds=300, engine=engine)
# result["old"]와 result["now"]에 관측 목록과 같은 길이의 검토 목록이 각각 있다.
```

- `observed`는 원래 I의 순서·좌표다. `review`의 `geometry_only`는 반대편 상자의 인덱스(0부터 시작)와 함께 위치가 대응했다는 뜻이다. 같은 차로 인증한 것이 아니다.
- `estimated_support`는 반대편 같은 위치에서 P가 유지 단서를 찾았다는 뜻이다. 확인된 새 관측으로 추가하지 않는다. `unknown`이면 단서를 확인하지 못했거나 질문을 제외했다. `queried`가 이를 구분한다. 어떤 경우에도 출차나 삭제 이벤트를 내보내지 않는다.
- `review` 함수에 같은 I의 기존 상자를 순서대로 넘기면 기본 검출을 다시 실행하지 않는다. CLI로 `python -B review_pair.py`를 실행하면 위 실험의 비공개 입력까지 필요하다. 이는 저장한 22쌍에서 지지 위치를 대조하는 검사이며 임의 사용자 영상의 자동 검색이나 앱 설치가 아니다.
