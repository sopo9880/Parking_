# EB01 · 실행과 재현

[연구 결과와 시연](../reports/evidence-bridge/README.md) · [실험 전 규약](PROTOCOL_ko.md) · [1차 결과 후 보충 규약](FOLLOWUP_ko.md) · [산식·범위](../reports/evidence-bridge/validation.md)

세 입력을 분리해 처리한다. 현장에 수동 주차면을 추가하거나 기존 프로그램을 수정하지 않는다. 공개 묶음의 검증, 합성 단위 검사, 인가된 연구용 원시 자료에서만 가능한 검산은 다음과 같이 구분한다. 명령은 저장소 루트 기준이다.

## 1. 자료 없이 가능한 검사

Python 3.11 이상에서 첫 명령은 표준 라이브러리만 필요하다. 두 번째는 `git` 전체 이력도 검사한다. 저장소를 얕게 받았거나 ZIP으로 받은 경우 두 번째 명령은 건너뛴다.

```text
python -B parking_reality_view/evidence_bridge/check_bundle.py
python -B parking_reality_view/evidence_bridge/check_bundle.py --history
```

검산기는 파일 목록, 바이트 단위 SHA-256, 문서 상대 링크, 원장 합계·판정·분할, 영상 기록, HTML에 들어간 집계와 표를 검증한다. [해시 목록](../reports/evidence-bridge/sha256sums.txt)은 자기 자신을 제외한 결과 폴더 파일을, [코드 해시](../reports/evidence-bridge/code_sha256.txt)는 이 폴더의 파일을 대상으로 한다. `--write`는 게시 전 제작 단계에서만 사용한다. 검증할 때 다시 만들면 안 된다.

합성 자료 검사에는 NumPy, SciPy, OpenCV가 필요하다. 실제 카메라, GPU, 가중치, 네트워크는 필요 없다. 연구 기기에서는 Python 3.12.10, NumPy 2.5.2, SciPy 1.18.1, OpenCV 5.0.0을 사용했다.

```text
python -B -m unittest discover -s parking_reality_view/evidence_bridge -v
```

[HTML](../reports/evidence-bridge/index.html)은 한 파일로 내려받아 오프라인 브라우저에서 연다. 키보드 좌우·탭·조건 단추로 전환한다. 원자료 경로, 외부 스크립트, 원격 폰트가 없다. Playwright Python, Edge, FFmpeg와 FFprobe가 이미 있는 기기에서는 아래를 실행할 수 있다. 기본값은 읽기 검사이며 `--render`는 제작 환경에서만 HTML의 데이터와 PNG·MP4·미디어 기록을 다시 쓴다.

```text
python -B parking_reality_view/evidence_bridge/demo.py
```

[시연 영상](../reports/evidence-bridge/comparison.mp4)은 실제 HTML에서 조건을 바꾼 9장면을 각 6초씩 보여 준다. 1600 × 900, H.264, 12 fps, 무음이다. 원본 CCTV를 재생하는 영상이 아니다.

## 2. 세 화면 스트리밍 인터페이스

[causal.py](causal.py)의 `ThreePanels`는 측정 시각이 같은 세 패널의 원 검출 목록을 받는다. 아래는 합성 입력이다. 출력의 위치는 차량 상자의 **해당 화면 화소 좌표**다. 카메라 간 좌표 변환이나 공통 바닥점이 아니다.

```python
import sys
sys.path.insert(0, "parking_reality_view/evidence_bridge")
from causal import ThreePanels

device = ThreePanels()
sample = [10, 20, 60, 50, 0.84, 2]  # x1, y1, x2, y2, confidence, class
for tick in range(3):
    device.push(tick / 2, [[sample], [], []])
out = device.push(1.5, [[], [], []])
assert out["visible_panel_counts"] == [1, 0, 0]
assert out["observations"][0]["held"] == 1
assert out["facility_total"] is None and out["ground_positions"] is None
assert device.push(2.0, [[], [], []])["visible_panel_counts"] == [0, 0, 0]
```

- 선행 검출과 같은 종류·화소 크기·규칙의 입력을 사용한다. 현장 재생은 세 화면을 고정된 순서로 2 Hz에 맞춘다. 샘플링 간격을 바꾸면 시간 규칙의 의미도 달라진다. 연결 중단이나 영상 전환 뒤에는 객체를 다시 만든다.
- `observations[i]`에는 S(원본), D(저신뢰 신규 보류), H(한 관측 유지), M(두 조건 결합), `held`, `dropped`가 있다. M의 마지막 `held`개가 잠정 위치다. `held == 0`이면 모두 현재 관측이다. `visible_panel_counts`는 M의 패널별 상자 수로 잠정 유지분을 포함한다.
- `record=False`는 확인할 시각에서 출력만 얻고 격자 이력에 넣지 않는다. 시각은 이 경우에도 증가해야 한다. `unique_vehicles`, `ground_positions`, `facility_total`은 미확정이다. 세 패널을 합쳐 정답으로 반환하지 않는다.
- [connections.py](connections.py)는 화면별 자동 위치가 주어진 경우 검출과 상대 밝기로 다른 화면의 같은 위치를 제안한다. [neighbours.py](neighbours.py)는 기존 연결 3쌍 이상의 지지가 있는 곳에서만 양방향 내삽을 시험한다. 이 위치 그래프를 현장의 세 입력에 무조건 적용하지 않는다.

## 3. 원자료가 있는 기기에서의 봉인 검증

공개 저장소만으로 현장 추론이나 채점 원본을 재생할 수 없다. 추가 다운로드나 설치를 자동으로 수행하지 않는다. 원자료와 이전 체크포인트는 인가된 로컬 폴더에 이미 있어야 한다.

|환경 변수|의미|
|---|---|
|`EVIDENCE_HOME`|기존 연구 자료의 상위 폴더. 기본값은 Windows의 `LOCALAPPDATA`|
|`EVIDENCE_WORK`|저장소 밖의 전용 봉인·예측 폴더. 새 실험은 별도 빈 폴더에서 수행|
|`EVIDENCE_CNR`|공개 CNR의 `camera1`~`camera9` 전체 사진을 둔 폴더|

필요 입력은 [localio.py](localio.py)의 해시를 참조한다. 이전 [공개 주차장 위치 연구](../clock_geometry/README.md)에서 생성한 검출·위치·세 화면·여섯 순서 합의 캐시와 공개 CNR 라벨, [검출기 이전 연구](../parking_detector/README.md)의 시간창 관측·현장 집계 원장, EPFL 공개 사진 및 라벨 압축본, [점유 대조점 검증](../overlap_evidence/points.py)의 로컬 보관본을 사용한다. 카메라·원장 접근 권한이 없다면 1번과 2번만 실행한다.

기존 봉인이 **그대로 있는** 연구 기기에서 `evaluate.py`는 1차 방식, `audit.py`는 별도 집계 방식으로 비교한다. 추론이나 학습을 다시 하지 않으며 원시 결과나 공개 파일도 다시 쓰지 않는다. 앞선 기록의 해시가 달라졌거나 코드가 변경됐다면 정상 결과를 흉내 내지 않고 중단한다. `python -O`로 단언을 끄지 않는다.

```text
python -B parking_reality_view/evidence_bridge/evaluate.py
python -B parking_reality_view/evidence_bridge/audit.py
```

기존 연구의 원본 봉인 파일에는 해당 실행의 소요 시간과 장치 정보가 포함된다. 새로운 기기의 재생에서 시간이나 하드웨어 버전까지 같은 SHA가 나온다는 뜻은 아니다. 새 결과를 만들 때는 독립 체크아웃과 별도 `EVIDENCE_WORK`를 사용하고, 원래 결과와 다른 경로에서 비교한다.

## 4. 추론부터 재생할 때의 순서

원자료를 갖춘 새 연구용 체크아웃에서만 필요하다. 앞 EPFL은 이미 보유한 YOLO26m 가중치, CUDA, PyTorch 2.11.0+cu128 및 Ultralytics 8.4.191을 사용했다. 출력 방식은 일대다, 입력 960, 신뢰도 0.25, NMS IoU 0.60, FP16, 배치 1이며 공공 교차로에서는 car만 남겼다. 원 추론 파일이 존재하면 봉인부터 확인한다. 같은 폴더에서 설정을 임의 변경하거나 봉인을 지우지 않는다.

```text
python -B parking_reality_view/evidence_bridge/early.py
python -B parking_reality_view/evidence_bridge/sequence.py
python -B parking_reality_view/evidence_bridge/places.py
python -B parking_reality_view/evidence_bridge/neighbours.py
```

처음 두 단계는 [앞 구간 검출](early.py)과 [시간 보정](sequence.py), 나머지는 [자동 위치 연결](places.py)과 사후 기하 확인이다. 라벨을 읽는 채점기는 별도 프로그램이다. [보충 규약](FOLLOWUP_ko.md)은 최초 채점 이후 작성했다. 단순 재생으로 사후 연구가 사전 연구로 바뀌지는 않는다.

새로운 복사본에서 집계를 별도로 만들려면 `evaluate.py --publish-aggregates` 다음 `audit.py --publish-summary`를 실행한다. 이 옵션들은 결과 JSON을 덮어쓴다. 원본 연구의 결과를 보존하고 변경된 공개물은 다시 검토한다. GPU 비결정성, 디코더와 라이브러리 버전 차이로 새 추론 결과가 달라질 수 있다. 검증했던 조건 외의 데이터로 일반화되지 않는다.
