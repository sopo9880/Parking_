# CM01 · 위치 기억과 단기 보정

[연구 결과](../reports/consensus-memory/README.md) · [상세 수치](../reports/consensus-memory/validation.md) · [주 계획](PROTOCOL_ko.md) · [후속 진단](DIAGNOSTIC_ko.md)

기존 화면에서 뽑은 상자만 사용한다. 사람이 그린 주차면, 첫 시각의 실제 대수, 수량 보정 상수, 검수점은 예측기의 입력이 아니다. 모델을 재학습·배포하지 않는다. 기준 연구 f8e5b25와 같은 파일 구조가 필요하다.

## 공개 사본에서 실행

저장소 전체를 받은 후 이 폴더에서 실행한다. 공개 수치·해시 검사는 Python 3.12 표준 라이브러리만 사용한다. 합성 시험은 NumPy와 SciPy가 필요하다. 실제 카메라·모델 파일과 유료 서비스는 필요 없다.

~~~powershell
python -B check_bundle.py
python -B -m unittest discover -s . -p "test_*.py"
python -B synth.py
# FFmpeg와 ffprobe가 있으면 영상 전체 디코딩
python -B demo.py
# 추가로 로컬 Edge와 Playwright가 있으면 오프라인 화면 확인
python -B demo.py --check-ui
~~~

대화형 시연은 [index.html](../reports/consensus-memory/index.html)을 로컬에서 연다. 별도 서버가 필요 없다. 합성 화면의 둘째 장에서 눈금을 움직이거나 자동 재생을 누른다. 공개 사진이나 현장 원본 픽셀을 넣지 않았다. [MP4](../reports/consensus-memory/comparison.mp4)는 같은 화면을 영상으로 기록한 것이다.

## 자료 보유 환경의 재현

실험에 사용한 환경은 Windows, Python 3.12, PyTorch 2.11.0+cu128, Ultralytics 8.4.191, OpenCV 5.0.0, RF-DETR 로더의 Transformers 5.27.1이다. 기존 [검출기 연구](../parking_detector/README.md), [시간 연구](../evidence_bridge/README.md), [VR01의 로컬 산출물](../visibility_rescue/README.md)을 먼저 보유해야 한다. 스크립트가 없는 가중치나 영상을 자동으로 다운로드하지 않는다. 이전 자료의 무결성 검증에 실패하면 진행하지 않는다.

- EVIDENCE_HOME은 선행 데이터 묶음이 있는 로컬 전용 상위 폴더다. 기본값은 Windows의 로컬 앱 데이터 폴더다. VR_WORK는 선행 자료 위치, CM_WORK는 이번 실험의 전용 위치를 지정한다. 리포지터리 내부는 허용하지 않는다.
- 검증된 동일 입력·코드에는 기존 예측을 다시 사용한다. 바뀐 환경에서는 새 외부 CM_WORK를 사용하고 기존 봉인을 수정하지 않는다. 모델은 이전에 보유한 로컬 CUDA 환경에서만 실행한다.
- 현장 검수점 도구와 공개 라벨 도구는 선행 연구의 이름이 중복되는 모듈이 있어 서로 다른 프로세스에서 실행한다. 숫자를 합칠 때는 동일한 봉인 묶음에 속해야 한다.

~~~powershell
# 기존 자료를 가진 환경의 연구용 Python에서만
python -B cm_run.py predict       # 3개 모델, 시간별 후보 고정, 이전 기준선 확인
python -B cm_run.py supplement    # 사후 소수 관측의 RF 추가 확인
python -B cm_run.py score         # 고정 예측으로부터 평가값 계산
python -B cm_run.py audit         # 수량·위치 검산 후 공개 기록과 대조
# 위 네 단계를 순서대로: python -B cm_run.py all
~~~

### Windows 클린 체크아웃의 줄바꿈

선행 연구 일부 파일에는 LF와 CRLF가 섞여 있었다. Git이 자동 변환하면 일반 체크아웃에서 이전 봉인이 맞지 않을 수 있다. 이때 과거 실험과 이번 실험의 로컬 봉인이 전부 있다면 **다음 명령만** 사용한다.

~~~powershell
python -B cm_run.py isolated
~~~

이 명령은 허용한 연구 코드·평가 입력을 외부 임시 폴더에 복사하고, 지정된 선행 파일에서만 줄 끝 후보를 비교한다. 과거 SHA-256과 바이트 단위로 정확히 일치하는 경우에만 사용한다. 원래 체크아웃·상위 브랜치·과거 봉인 파일은 바꾸지 않는다. 해시 검사를 생략하거나 달라진 코드의 실행을 허용하지 않는다. 원본 정답과 모델 없이 공개 Git만 받은 환경에서는 첫 절의 공개 검사까지 가능하다.

본 연구에서는 주 결과를 본 뒤 후속 질문을 고정했다. 위 명령은 지금 확정된 두 실험을 재현하는 순서다. 부동소수점·검출 엔진 차이가 있으면 동일 결과를 가정하지 말고 원인을 먼저 살펴야 한다. 시간 측정 값은 재현 비교에서 제외한다.

## 파일 역할

|단계|파일|
|---|---|
|원본 확인, 외부 저장, 입력 해시와 기존 모델|vault.py, perturb.py|
|관측별 위치 기억과 단기 보정, 후보 봉인|memory.py, cm_predict.py|
|수량·검수점·공개 위치·무변화 시험|cm_field.py, cm_public.py|
|후속 시각 이동 분해와 다른 검출기 확인|cm_witness.py, cm_diagnostic.py|
|별도 계산과 집계 내보내기|cm_audit.py, cm_release.py, cm_run.py|
|합성 시험, 동작 예시, HTML 및 MP4|test_memory.py, test_diagnostic.py, synth.py, brief.html, demo.py|
|공개 산술·파일 무결성 검사|check_bundle.py|

## 공개 자료를 새로 만들 때만

cm_release.py는 기본적으로 외부 작업 폴더에서 집계하고 기존 공개 수치와 대조한다. 의도적으로 새 버전을 만들 때만 --release를 사용해 집계 두 개를 갱신한다. synth.py --render는 합성 24단계를, demo.py --render는 오프라인 HTML·세 PNG·MP4를 생성한다. 화면·영상과 텍스트를 검토하고 마지막에만 check_bundle.py --write로 두 연구 폴더의 체크섬을 다시 만든다. 체크섬 파일은 자기 자신을 포함하지 않는다.

공개 범위는 기존 [게시 원칙](../ARTIFACT_PUBLICATION_ko.md)을 따른다. 현장 원본, 프레임·차량별 상세 결과, 가중치, 키·경로·모델 캐시를 새 브랜치에 넣지 않는다.
