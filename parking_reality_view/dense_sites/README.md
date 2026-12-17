# DS01 · 로컬 실행과 검산

[실험 결론과 합성 시연](../reports/dense-sites/README.md) · [수치표](../reports/dense-sites/tables.md) · [판정 근거](../reports/dense-sites/validation.md) · [실험 순서](../reports/dense-sites/journal.md)

운영 프로그램이 아닌 연구 모듈이다. **공개 저장소만으로 가능한 검산**과 이전 연구의 **고정 입력까지 필요한 재실험**을 구분한다. GPU나 원본 없이도 첫 절과 영상 재생을 확인할 수 있다.

## 1. 공개 자료 검산

저장소 전체를 체크아웃하고 루트에서 시작한다. Python 3.12 기준이다. `-O`는 쓰지 않는다. 아래 첫 두 명령은 외부 모듈 없이 동작한다.

```powershell
Set-Location parking_reality_view/dense_sites
python -BS check_bundle.py
python -BS -m unittest -q test_public

# NumPy를 쓸 수 있으면 날짜 구간까지 다시 계산한다.
python -B check_bundle.py --math

# 연구용 의존성이 있을 때 사진이나 가중치 없이 전체 단위 시험
python -B -m unittest -q test_ds test_model test_companion test_public
```

- [검산기](check_bundle.py)는 코드·보고 폴더의 파일 목록과 [SHA-256 명세](../reports/dense-sites/sha256sums.txt), 동결 지문 간 연결, 학습 예산과 개발 문턱, 날짜·카메라 합계, A·B 및 W 판정, 끝점·오경보 손익, 교차 비교, 숫자표와 HTML 생성 결과를 확인한다. 명세 기준은 `parking_reality_view`이며 목록 자체는 제외한다. `--write --math`는 명세가 없을 때만 쓰는 제작용 명령이다.
- 표준 라이브러리 경로는 기록된 신뢰구간을 쓰고, `--math`는 NumPy로 날짜 20,000회 재표집을 반복한다. 공개 단위 검사 14개에는 오경보·합계·판정·봉인 지문을 의도적으로 바꾸어 실패를 확인하는 검사가 있다. 전체 70개에는 전자의 14개가 포함된다.
- 공개 검산은 계산의 일관성 확인이다. 사진을 다시 판독하거나 차량 ID를 사람에게 재판정받는 과정이 아니다. 원본에서 한 [별도 검산](audit_ds.py)의 결과는 [주 시험](../reports/dense-sites/audit.json), [교차 시험](../reports/dense-sites/cross-counts.json), [결합 시험](../reports/dense-sites/companion.json)의 합산 기록으로 남겼다.

## 2. 시연과 화면 확인

[단일 HTML](../reports/dense-sites/index.html)은 내려받아 직접 연다. 키보드 좌우나 아래 메뉴로 이동하고 위쪽 선택 단추로 조건을 바꾼다. 표지의 합성 그림에서는 판독 순서를 조절할 수 있다. [MP4](../reports/dense-sites/DS01.mp4)는 1600×900, 30fps, 무음 136초다.

```powershell
# FFmpeg와 FFprobe만 설치되어 있으면 모든 영상 프레임을 검사할 수 있다.
python -B render_ds.py --mode decode

# 아래는 Python Playwright, 설치된 Edge, 한글 글꼴, FFmpeg·FFprobe가 필요하다.
$env:DS_STORE = Join-Path $env:LOCALAPPDATA 'DS01-display-check'
python -B render_ds.py --mode verify
```

시연은 [집계에서 만든 문장](cards_ds.py)과 [오프라인 벡터 도식](exhibit.template)만 쓴다. 공개 화면 19개 조건을 여섯 해상도로 확인한다. 브라우저는 외부 연결을 막은 별도 실행이며 중간 캡처는 Git 밖에 둔다. `--mode render`는 HTML·표지·영상·화면 기록을 새로 쓰는 제작자용이다. 브라우저, 글꼴과 인코더에 따라 영상 해시는 바뀐다. 확인용 체크아웃에서는 `verify`만 사용한다.

## 3. 모델 실험의 선행 조건

- [측정 환경](../reports/dense-sites/fit-D.json): Windows, Python 3.12.10, NumPy 2.5.2, SciPy 1.18.1, OpenCV 5.0.0, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, CUDA 12.8, RTX 5060 Ti, Ultralytics 8.4.191. 시연 제작은 별도 Python의 Playwright 1.64.1을 사용했다. CPU에서 판정 산술과 합성 검사는 가능하나 실제 학습·예측에는 CUDA BF16 지원이 필요하다.
- [SR01](../reveal_detector/README.md) · [LE01](../link_evidence/README.md) 코드와 권한이 있는 고정 입력을 준비한다. 공개 저장소에 개별 차량 기록과 학습 가중치는 없다. 임의 예측이나 다른 판본으로 대체해 지문 검사를 우회하지 않는다. 공개 사진·가중치는 각 이용 조건을 따르며 재배포하지 않는다.
- `PARKING_METAPKLOT`: [MetaPKLot 판본](https://github.com/DSBD-Research/MetaPKLot-Dataset/tree/9218800c4eb2b7c1b17b51c8cdb07ad51686f8a2)의 PKLot·CNRPark-EXT 원본, `annotations/original/cars`의 12개 압축 묶음. [선행 입력 지문](../reports/reveal-detector/split.json).
- `LE_INPUT`: SR01 보존 폴더의 `roster-private.json`, `test`의 고정 예측, `exchange/roster-private.json`, `exchange/pred`의 X 예측.
- `LE_STORE`: LE01 보존 폴더의 `sources.json`, `extra-private.json`, `base-extra.json`와 그 상세본, train·test·x·extra의 `*-reference-private.json`, `H-private.json`, `transfer-H-private.json`. 원래 주석 지문·선행 예측을 읽기만 한다.
- `DS_INIT`: 신뢰하는 로컬 ResNet18 초기 파일. SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. 자동 다운로드는 하지 않는다.
- `DS_STORE`: Git·원자료·선행 자료·모델 폴더 모두와 겹치지 않는 비공개 작업 폴더. 새 실행에는 빈 별도 경로를 정한다. 모델, 개별 예측과 상세 레코드가 생기므로 통째로 외부에 전송하거나 Git에 추가하면 안 된다.

## 4. 고정 입력으로 새 실험을 복원하는 순서

아래 문자열은 예시 경로다. 데이터 보존본이나 이전 실행을 덮어쓰지 않는다. 코드는 명시적 새 작업 폴더를 사용하고, 기존 지문이 다르면 중단한다. 선행 입력을 읽는 연구 경로는 외부 소켓 연결을 막는다.

```powershell
$env:PYTHONUTF8 = '1'
$env:LE_INPUT = 'D:\Research\SR01-frozen'
$env:LE_STORE = 'D:\Research\LE01-frozen'
$env:PARKING_METAPKLOT = 'D:\Data\MetaPKLot'
$env:DS_INIT = 'D:\Models\resnet18-f37072fd.pth'
$env:DS_STORE = 'D:\Research\DS01-new'
function RunDS { & python -B @args; if ($LASTEXITCODE -ne 0) { throw "DS01: $args" } }

# 주 시험: 학습, 개발, 예측 고정, 채점과 별도 배정 검산
RunDS data_ds.py
RunDS train_ds.py D R
RunDS run_ds.py dev
RunDS run_ds.py predict
RunDS run_ds.py score
RunDS audit_ds.py

# 탐색: 홀수 시야 학습, 확대 포함 예측, 교차 채점과 반복 오판
RunDS odd_ds.py
RunDS cross_ds.py
RunDS cross_score.py
RunDS continuity.py

# 별도로 남긴 사진의 두 검출기 결합
RunDS companion.py freeze
RunDS companion.py score
```

각 명령은 별도 프로세스로 실행한다. O는 `DS_STORE/odd`에서 D와 같은 함수를 재사용해 학습하므로 하위 폴더의 파일 이름은 `D.pt`다. [O의 별도 기록](../reports/dense-sites/odd.json)에 학습 대조를 보존한다. D는 상위 폴더에 따로 둔다. 원본 크기의 I·H·D는 교차 실험에서 다시 실행하지 않는다. 검토 함수 재생 검사만 예외다.

동일 시드·입력에서도 학습 실행 환경과 수치 구현, 시간 기록, 모델 직렬화가 달라질 수 있다. 지문 불일치 시 기존 발표 자료를 덮지 말고 해당 새 실행의 결과로 분리한다. `reports/dense-sites`는 검토한 공개 집계만 골라 놓은 폴더다. 학습과 채점 산출물은 먼저 저장소 밖에 남는다. `tables_ds.py`는 공개 집계에서 표를 다시 쓰는 제작자용이고, 검산만 할 때는 `check_bundle.py`로 충분하다.

## 5. 검토 전용 함수

[review_ds.py](review_ds.py)는 발표한 D와 같은 해시의 로컬 가중치가 있을 때만 실행한다. `python -B review_ds.py`로 10개 카메라의 첫·마지막 합계 20쌍을 재생해 고정 결과와 비교한다. 새로운 학습 결과가 원래 D의 해시와 다르면 이 검사를 건너뛰고 별도 실행으로 취급한다.

```python
from review_ds import inspect_pair, load_detector

net = load_detector()
result = inspect_pair(old_bgr, now_bgr, seconds, (old_i, now_i), net)
```

입력은 같은 고정 카메라·같은 날의 동일 크기 uint8 BGR 사진 두 장, 간격 초(0 초과 1,860 이하), 각 사진의 기존 I 상자 목록(원래 화소 xyxy)이다. 동일 카메라와 날짜는 호출자가 보장한다. `old`, `now` 각각에 원래 관측 `observed`와 분리된 `review`가 돌아온다. 새 후보의 `other`는 상대편 목록의 연결 인덱스일 뿐 차량 신원 정보가 아니다. 두 끝을 이은 `estimated_link`는 추정, 짝이 없는 `unknown`은 미확인이다. 삭제·경보 보류·고유 대수 합산을 실행하지 않는다.
