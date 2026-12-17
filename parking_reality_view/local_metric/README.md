# LM01 · 첫 장면의 차량으로 영상의 눈금 추정하기

[연구 결과와 시연](../reports/local-metric/README.md) · [전체 측정표](../reports/local-metric/tables.md) · [사전 기준](PROTOCOL_ko.md) · [설정](FREEZE_ko.md) · [검산의 범위](../reports/local-metric/validation.md)

`metric.py`는 영상의 지면에 놓인 사각형들에서 화면의 위치와 방향에 따라 달라지는 미터 단위를 추정한다. 사각형은 **앞뒤를 구별하지 않은 차량의 지면 윤곽**이다. 이 라이브러리는 동영상에서 윤곽을 검출하거나 주차면을 직접 찾지 않는다. 번호판, 실제 지도나 카메라 보정점을 입력하지 않는다.

## 공개 결과 확인

저장소의 이 연구와 [MS01 모듈](../motion_sign/README.md)을 함께 둔다. 개발 자료의 재사용 여부를 확인하려면 [선행 자료 명세](../reports/motion-sign/inputs.json)도 필요하다. 저장소 루트에서 시작한다.

~~~powershell
Set-Location parking_reality_view/local_metric
python -B -S check_bundle.py
~~~

추가 패키지, 네트워크, 모델, 원본 주석 없이 실행된다. [SHA-256 목록](../reports/local-metric/sha256sums.txt)은 parking_reality_view 기준이며 자기 자신은 제외한다. 코드 봉인·입력 분리·기하 및 행동 집계·신뢰 구간·판정·[보조 분석](DIAGNOSTIC_ko.md)·자동 표와 HTML을 검사한다. `--quick`은 전체 재집계를 생략한다. `--write`는 제작자가 확정한 파일로 목록 자체를 갱신하므로 검증에는 쓰지 않는다.

~~~powershell
# NumPy와 SciPy가 있는 환경에서 합성 단위 시험
python -B -m unittest discover -q
# FFmpeg와 ffprobe가 있다면 게시물 전체를 디코딩
python -B render_lm.py decode
~~~

## 임의 사각형으로 시험

같은 시점에서 순환 순서로 적은 4개 꼭짓점이 차량 한 대다. 가정한 긴 변의 끝이 첫 두 점이 되도록 한다. 실제 차량의 앞을 표기할 필요는 없다. 길이와 폭의 공통 가정은 4.7m와 2.0m다. 다음은 20개의 가상 윤곽으로 다른 물체의 8m 이동 거리를 복원한다.

~~~python
import numpy as np
from metric import fit, map_points

def image(xy):
    return (xy @ np.array([[23., 0.], [2., 15.]])) / (1 - .022*xy[..., 1:])

centers = np.array([[x, y] for x in (-8,-2,4,10) for y in (-6,-3,0,3,6)])
shape = np.array([[-2.35,-1],[2.35,-1],[2.35,1],[-2.35,1]])
h = fit(image(centers[:, None] + shape), "P")
if h is None:
    print("근거 부족")
else:
    points = map_points(h, image(np.array([[-6., -6.], [2., -6.]])))
    if np.isfinite(points).all():
        print(round(np.linalg.norm(points[1] - points[0]), 3))  # 8.0
~~~

사각형 12개 미만, 거의 일직선인 배치, 최적화 실패 등에서 `fit`은 `None`을 돌려준다. `map_points`는 변환할 수 없는 점을 NaN으로 남긴다. 결과 좌표축은 임의이므로 서로 다른 카메라의 위치를 직접 빼면 안 된다. [예시 생성 코드](demo_lm.py)의 더 강한 원근 조건은 이상적인 사각형만 있어도 오차가 발생하는 반례다.

## 공개 수치 자료부터 재현

사용 환경: Python 3.12.10, NumPy 2.4.6, SciPy 1.17.1, requests 2.34.2. GPU나 가중치는 필요 없다. 저장소 밖의 새 로컬 경로와 수 GB의 여유 공간을 사용한다. 이미 받은 공개 주석이 있다면 `DLP_EXISTING`을 그 JSON 파일이 있는 폴더로 정할 수 있다. 최초 메타데이터 조회는 여전히 필요하다.

~~~powershell
$env:MS_STORE = Join-Path $env:LOCALAPPDATA ('LM01-repro-' + [guid]::NewGuid())
python -B data_lm.py
~~~

이 단계만 [Zenodo의 공개 자료](https://zenodo.org/records/10084683)를 요청한다. 사진·영상·모델을 내려받지 않는다. 원 출처의 DOI·라이선스·파일 크기·MD5를 확인하고 [공개 지문](../reports/local-metric/inputs.json)과 SHA-256을 대조한다. 네트워크 오류가 있었다면 같은 작업 경로에서 다시 실행할 수 있다. 검증된 파일은 유지한다.

~~~powershell
python -B predict_lm.py dev
python -B predict_lm.py test
$published = '../reports/local-metric'
function Assert-Same($name) {
    $a = (Get-FileHash (Join-Path $env:MS_STORE $name)).Hash
    $b = (Get-FileHash (Join-Path $published $name)).Hash
    if ($a -ne $b) { throw "지문 차이: $name" }
}
Assert-Same dev-seal.json
Assert-Same test-seal.json
python -B score_lm.py dev
python -B score_lm.py test
python -B audit_lm.py
python -B sensitivity_lm.py
python -B limits_lm.py
foreach ($f in 'dev-counts.json','test-counts.json','dev-results.json','test-results.json','audit.json','sensitivity.json','limits.json') {
    Assert-Same $f
}
~~~

판독기에는 중심 관측과 첫 시각 윤곽만 제공한다. G는 진단 전용이다. 로컬 예측은 압축 파일 자체가 아니라 배열의 모양·자료형·바이트로 봉인한다. 채점은 게시된 지문을 요구한다. 환경이나 부동소수점 차이로 지문이 일치하지 않으면 멈추고 차이부터 조사한다. 원래의 지문이나 수치를 덮어쓰지 않는다. 검증할 때는 각 Python 명령의 종료 코드가 0인지 확인한다.

## 시연 화면

[오프라인 HTML](../reports/local-metric/index.html)을 원본으로 저장해 브라우저에서 연다. 네트워크 연결과 외부 글꼴이 없어도 조작할 수 있다. 첫 장의 도형은 실제 영상이 아니다. 공개 시연에서 사용한 기하 연산은 [예시](demo_lm.py), 비교 수치와 해설은 [화면 구성](exhibit.py), [집계표](report_lm.py)에서 만든다.

~~~powershell
# MS_STORE는 저장소 밖 로컬 경로, Playwright 1.64.1 · Edge · FFmpeg/ffprobe 9.0 사용
python -B render_lm.py check
~~~

브라우저를 오프라인으로 띄워 17장면과 6가지 화면 폭을 확인하며 동영상 전체를 복호화한다. `demo_lm.py`와 `render_lm.py render`는 생성용 명령으로 연구 보고서 파일을 다시 쓴다. 이미 게시된 사본 검증에는 사용하지 않는다. 브라우저·글꼴·인코더에 따라 생성한 그림과 영상의 바이트가 달라질 수 있다.
