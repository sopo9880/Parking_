# AB01 · 세 화면 관측의 중복 차량 연결과 조건부 대수 범위

[연구 결과](../reports/assignment-bounds/README.md) · [70초 영상](../reports/assignment-bounds/AB01.mp4) · [검산표](../reports/assignment-bounds/validation.md) · [사전 규약](PROTOCOL_ko.md) · [채점 취급](SCORING_ko.md)

마지막 1초의 개별 점 궤적을 확인해 동일 차량 연결과 서로 양립할 수 없는 관측을 분리한다. 주차면, 차량 ID, 초기 대수, 카메라 좌표를 사용자가 제공할 필요가 없다. 주차장 전체 차량의 실측이나 운영용 검출기를 제공하지 않는다.

## 공개 체크아웃만으로 검사

아래 명령은 저장소 안의 **parking_reality_view**에서 순서대로 실행한다. Python의 -O 최적화는 쓰지 않는다.

~~~powershell
python -B assignment_bounds/check_bundle.py
python -B -m unittest discover -s assignment_bounds -p "test_*.py" -v
python -B assignment_bounds/render.py
python -B assignment_bounds/render.py --ui
~~~

- 첫 줄은 표준 라이브러리만 쓴다. 해시·링크·집계 보존 관계·사전 판정과 HTML 안 수치가 일치하는지 검사한다. 작은 제약의 전수 검증은 두 번째 명령이다. 이 두 명령은 비공개 원본이나 가중치를 요구하지 않는다.
- 세 번째는 FFmpeg와 ffprobe를 이용해 전체 영상을 디코딩하고 화면 전환·스트림 속성을 검사한다. 네 번째는 Playwright와 설치된 Edge를 추가로 사용해 6개 해상도, 선택 12가지, 화살표·순환 이동을 오프라인으로 검사한다. 미리보기는 체크아웃 밖에만 쓴다. 대화형 시연은 [index.html](../reports/assignment-bounds/index.html) 한 파일을 내려받아 열면 된다.
- 확인한 환경은 Windows, Python 3.12.10, NumPy 2.4.6, SciPy 1.17.1, Playwright 1.64.1, FFmpeg 9.0이다. 영상·포스터 재생성은 제작자만 render.py --render, 해시 갱신은 check_bundle.py --create를 사용한다. 기존 공개본의 무결성 확인에 이 옵션은 불필요하다.

### 작은 예제로 범위 계산

~~~powershell
cd assignment_bounds
python -B -c "from constraints import interval; d={0:'MM',1:'SS',2:'MS'}; print(interval(d, motion=False), interval(d), interval(d, [[(0,0),(2,0)],[(1,0),(2,1)]]))"
~~~

출력은 [2, 6], [4, 6], [4, 4]다. M은 움직임, S는 정지, ?는 미상이다. 인덱스는 각 화면의 입력 순서이지 차량 ID가 아니다. 잘못된 상태가 강제 연결 안에 있으면 None이다. 세 화면의 각 관측이 실제 다른 차 한 대를 나타낼 때만 성립하는 계산이다. [증명](../reports/assignment-bounds/validation.md)

## 기존 승인 자료가 있는 연구 환경에서만

기본 입력 상위 폴더는 LOCALAPPDATA다. 다른 위치면 AB_HOME으로 지정한다. AB_WORK는 Git 밖의 새로운 비공개 출력 위치로 지정한다. 이미 동결한 파일을 다른 내용으로 덮어쓰지 않는다. 분석과 채점 중 Python의 네트워크 연결을 차단한다. 입력 수집이나 모델 호출은 하지 않는다.

1. [선행 교통 기하](../clock_geometry/PUBLIC_ko.md)와 [도로](../clock_geometry/ROAD_ko.md)의 저장 주석 및 카메라 쌍별 C·D 변환/예측 파일이 필요하다. 기존 공개 봉인의 SHA-256과 대조한다. 형식과 상대 경로는 ab_store.py에 명시했다.
2. [가상 주차 시험](../blind_layout/README.md)의 익명 좌표와 별도 정답 묶음, [CE01](../crossview_evidence/README.md)의 현장 검출 캐시, 동기 판단 집계와 빈 검토표의 제출 여부를 확인할 수 있어야 한다. 제출 내용·과거 차량 수·시각별 주석은 현장 예측에 사용하지 않는다.
3. 다음 명령은 각각 **별도 프로세스**로 실행한다. 하나라도 실패하면 다음 단계로 진행하지 않는다.

~~~powershell
python -B assignment_bounds/infer.py
python -B assignment_bounds/score.py
python -B assignment_bounds/stress.py
python -B assignment_bounds/audit.py
python -B assignment_bounds/ablate.py freeze
python -B assignment_bounds/ablate.py compare
python -B assignment_bounds/publish.py
~~~

|파일|역할|
|---|---|
|ab_store.py, infer.py|원본 해시와 출력 위치 확인, ID 열이 빠진 좌표 로딩, 세 카메라별 예측과 봉인|
|trajectories.py|상호 최근접 과거 궤적, 위치 전달, 5초 시차 대조|
|constraints.py|완전 묶음·충돌 처리, 기본/W/고정/Q의 정확한 하한·상한|
|score.py|예측 봉인 확인 후 별도 주석 ID를 열어 평가, 기존 A·C·D 검산|
|stress.py, audit.py|[시각·좌표 흔들림](DIAGNOSTIC_ko.md), 별도 연결 계산과 조합 탐색, 반복 분리|
|ablate.py|[위치 폭과 이동 조건 분리](ABLATION_ko.md). 8조건을 저장한 다음 ID 대조|
|publish.py|공개 허용 집계만 재구성하고 저장된 공개본과 바이트 대조|

파일 해시는 당시 로컬 환경의 부동소수점 연산과 gzip 바이트까지 포함한다. 다른 환경에서 해시가 다르면 중지해 입력과 계산 차이를 먼저 조사한다. 해시 검사 자체를 풀어 원래 실험을 재현했다고 주장하지 않는다. 공개 검증은 개별 기록을 추출하거나 원본 검출의 정확도를 새로 증명하지 않는다.
