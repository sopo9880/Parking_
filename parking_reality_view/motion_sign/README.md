# MS01 · 궤적의 부호를 읽는 독립 실험

[결론·영상](../reports/motion-sign/README.md) · [계산표](../reports/motion-sign/tables.md) · [근거와 한계](../reports/motion-sign/validation.md) · [연구 기록](../reports/motion-sign/journal.md)

운영 코드에 연결되지 않는 5Hz 사후 분석기다. 차체가 향하는 쪽과 진행 방향이 같은지 반대인지 추정한다. 미확인을 별도로 남긴다. 사람이 주차면·초기 차량 수·카메라 간 대응점을 입력할 필요가 없다.

## 결과만 확인하기

Python 3.12 기준. 저장소 루트에서 다음과 같이 실행한다. 공개 검산에는 모델·사진·인터넷·비공개 파일·추가 패키지가 필요 없다. GitHub 웹의 코드 미리보기로는 HTML이 실행되지 않는다. [단일 HTML](../reports/motion-sign/index.html)을 원본 파일로 저장해 브라우저에서 열거나 [무음 영상](../reports/motion-sign/MS01.mp4)을 재생한다.

```powershell
Set-Location parking_reality_view/motion_sign
python -B -S check_bundle.py
```

[SHA-256 목록](../reports/motion-sign/sha256sums.txt)의 기준 폴더는 parking_reality_view다. 목록 자체를 제외한 이 연구 파일 전체를 대조한다. 입력 출처와 합계·판정·시작 시각 차이·층화 재표집·생성한 본문 표와 시연 화면이 일치하는지 확인한다. `--quick`은 반복 재표집을 생략한다. `--write`는 제작자가 수정을 끝낸 뒤에만 쓰는 목록 갱신 명령이다. 검증에서 기존 지문을 덮지 않는다. 공개 검산은 측정값의 일관성 검사이며 원본에서 다시 주행하거나 실차 기어를 확인하는 과정과 다르다.

```powershell
# NumPy와 SciPy가 있는 환경의 합성 검사
python -B -m unittest discover -q
# FFmpeg·ffprobe가 있는 환경에서 MP4 전체 복호화
python -B render.py decode
```

## 새 중심점 열을 독립적으로 시험하기

[알고리즘](motion.py)은 시각별로 정렬한 정수 틱과 두 좌표만 받는다. 강제로 연결하는 oracle 인수는 대조군 전용이다. 기본 함수는 자동으로 관측을 잇고 각 이동 구간의 부호를 추정한다. 좌표는 영상 화소처럼 한 번 정한 단위를 계속 사용해야 한다. 같은 시각 안에서는 x,y 오름차순으로 입력한다. 서로 다른 카메라의 점을 같은 배열에 섞지 않는다.

```python
import numpy as np
from motion import METHODS, infer

t = np.arange(96, dtype=np.int32)
x = np.r_[np.arange(49)*2.75, np.full(10, 132.), 132.-np.arange(37)*1.625]
points = np.column_stack([x, np.full(96, 42.)])
tracks, states = infer(t, points)
print(states[:, METHODS.index("M")])
```

- 값 1은 전진 추정, −1은 후진 추정, 2는 부호 미확인, 0은 이동 근거 부족이다. 0은 주차 확정이 아니다. 관측이 없는 시각의 출력 행은 없다.
- 추적선 번호는 이번 호출 안에서만 유효하다. 다시 등장한 차가 같은 차량인지, 정차했는지, 시설을 나갔는지 판정하지 않는다.
- [좌표 단위 대조](units.py)의 `canonical(t, points)`는 첫 10초에 충분한 점이 없으면 `None, None`을 반환한다. 이 예시처럼 한 대의 궤적만 있을 때 사용할 수 없다. 크기를 맞추는 기준은 물리적 길이가 아니다.
- 이 예시는 상태열이다. 구간을 세는 기준은 [채점 규약](PROTOCOL_ko.md)과 [구간 함수](measure.py)에 있다.

## 숫자 자료부터 재현하기

**환경:** Python 3.12.10, NumPy 2.4.6, SciPy 1.17.1. HTTP 내려받기는 requests를 사용한다. 알려진 입력 지문·환경은 [자료 명세](../reports/motion-sign/inputs.json)와 [판독 명세](../reports/motion-sign/test-seal.json)에 있다. GPU·가중치·추론 서비스는 필요 없다. 원본 주석과 작업 파일은 외부로 공유하지 않는 로컬 폴더에만 저장한다. 저장소 밖의 비어 있는 경로를 사용한다. 숫자 자료와 배열, 영상 재생성까지 고려해 수 GB 이상의 여유 공간이 필요하다.

```powershell
$env:MS_STORE = Join-Path $env:LOCALAPPDATA ('MS01-reproduction-' + [guid]::NewGuid())
# 선택: 기존 공개 DLP JSON 경로를 DLP_EXISTING 환경변수로 지정하면 일치하는 파일만 복사한다.
python -B sources.py --dates-only
python -B sources.py --scenes 1 2 10 11 12 13 14 16 18 20 22 23 26 27 29 30
```

위 두 명령만 공개 저장소에 접속한다. 숫자 주석만 내려받는다. 출처는 [연구팀](https://sites.google.com/berkeley.edu/dlp-dataset)과 [Zenodo 자료](https://zenodo.org/records/10084683)다. 이미 받은 파일의 길이와 게시 MD5를 먼저 확인한 뒤 로컬 SHA-256도 비교한다. 30편 날짜와 선택한 16편의 내용 지문은 서로 다른 파일이다.

```powershell
# 먼저 기존 판독을 재현한다. 새 판독을 원래 지문으로 바꾸어 끼우지 않는다.
python -B blind.py dev
python -B blind.py test
python -B units.py --scenes 12 13 14 16 18 20 22 23 26 27 29 30
# 로컬에 생성한 dev-seal.json, test-seal.json, scale-seal.json을 보고서의 동명 파일과 비교한다.
python -B evaluate.py dev
python -B evaluate.py test
python -B judge.py
```

USB나 복사본에서 실행할 때도 원래의 Git 파일을 변경하지 않는다. 시험을 나누려면 blind.py test 뒤에 `--scenes 12 13`처럼 지정하고 units.py에도 원하는 편 번호를 지정한다. 각 편의 개별 지문이 모두 모여야 통합 지문을 생성한다. 판독 입력과 코드가 다르면 원래 지문을 다시 만들지 말고 원인을 확인한다.

```powershell
# 개발 세 화면은 공개 데이터가 아니다. 이미 공개한 합계만 로컬에 복사하면 추가 시험도 검산할 수 있다.
Copy-Item -LiteralPath ../reports/motion-sign/scale-site.json -Destination $env:MS_STORE
python -B units_eval.py
python -B audit.py
```

[원래 각도·선형 배정과 다른 검산](audit.py)은 프레임 목록, 각도 차이, 정수 교집합, 이분 그래프 증가 경로, NumPy 백분위를 쓴다. 입력 센서의 순서와 합성 잡음 생성은 원래 코드를 공유한다. 사용자가 보유한 기존 검출 캐시가 있는 환경만 MS_BOX_CACHE에 해당 파일 경로를 지정하고 위 복사 대신 `python -B adapter.py`, `python -B units.py --site`로 합계를 다시 얻을 수 있다. 카메라 정답을 수집하거나 현장 자료를 새로 촬영하지 않는다.

## 시연 점검과 제작

[합성 예시](toy.py)로 직접 만든 96표본 세 개를 [같은 알고리즘](motion.py)으로 계산했다. 실제 차량 궤적을 변형한 그림이 아니다. 도식은 가상 시간 19초를 영상에서 약 10초로 압축한다. 0.2초 단위를 화면에 표시한다. [생성 코드](show.py)와 [오프라인 레이아웃](player.template)을 함께 제공한다.

```powershell
# MS_STORE는 별도 경로. Python Playwright, 로컬 Edge, 한글 글꼴과 FFmpeg·ffprobe 필요
python -B render.py check
```

화면 크기 6개에서 17장면, 키보드·슬라이더·재생을 확인한다. 저장한 파일은 브라우저에서 네트워크를 차단한 채 검증한다. 제작자용 `python -B render.py render`는 HTML·표지·영상과 기록을 다시 작성한다. 글꼴과 브라우저·인코더 판본에 따라 픽셀과 파일 바이트는 달라질 수 있다.
