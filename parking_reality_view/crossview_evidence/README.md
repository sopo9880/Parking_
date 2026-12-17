# CE01 · 국소 외관 변화의 화면 간 대응

[결론과 시연](../reports/crossview-evidence/README.md) · [검증 내역](../reports/crossview-evidence/validation.md) · [주 규약](PROTOCOL_ko.md) · [보충 규약](DIAGNOSTIC_ko.md)

기준 d07a895. 자동 위치의 전후 패치 차이를 다른 화면의 변화 시점과 대조한다. 현장에서는 검출 상자 없이 48칸으로 나누고 카메라별 시차 후보를 찾는다. **연구용이며 운영 엔진을 호출하거나 변경하지 않는다.** 모든 명령의 작업 디렉터리는 저장소 안 parking_reality_view다. Python의 -O 최적화는 사용하지 않는다.

## 공개 파일만 있는 경우

```powershell
python -B crossview_evidence/check_bundle.py
python -B -m unittest discover -s crossview_evidence -p test_ce.py -v
python -B crossview_evidence/render.py
```

- 첫 명령은 Python 표준 라이브러리로 파일 해시·링크·수량 및 위치 집계를 검산한다. 원본 확인이나 모델 재학습이 아니다. 두 번째는 작은 합성 자료와 공개 집계로 시차 방향, 시간 경계, 무관 신호, 동률, 불완전 연결, 결측, 차감 분해를 검사한다. Python 3.12.10, NumPy 2.4.6, OpenCV 4.13.0, SciPy 1.17.1에서 실행했다.
- 세 번째 명령은 집계와 HTML 데이터의 일치를 검사하고 ffprobe·FFmpeg로 H.264 영상 전체를 디코딩한다. 영상이 필요 없으면 [오프라인 HTML](../reports/crossview-evidence/index.html) 하나만 열어도 된다. 좌우 화살표와 상단의 장면 버튼, 첫 세 화면의 선택 버튼을 지원한다.
- UI까지 재검사하려면 로컬에 Edge와 Playwright가 설치된 상태에서 `python -B crossview_evidence/render.py --ui`를 실행한다. 실행 환경은 Playwright 1.64.1과 FFmpeg 9.0이다. 화면 내부는 오프라인이며 공개 디렉터리 밖에 미리보기만 쓴다. `--render`는 해당 HTML에 집계를 심고 CE01.png와 CE01.mp4를 **다시 쓰는 제작 전용** 옵션이다. 문서와 자산에 변경이 있는 제작자만 `check_bundle.py --create`로 해시 목록을 다시 만든다.

## 승인된 입력이 이미 있는 로컬 연구 환경에서만

이 작업은 원본을 다운로드하거나 새 모델을 실행하지 않는다. 검출기 성능을 다시 무작위로 비교하는 연구가 아니다. 준비된 선행 자료와 코드 버전이 다르면 검사를 중단한다. 입력 원본·가중치·예측 원장은 저장소에 들어 있지 않다.

- 선행 [시계·기하 코드](../clock_geometry/README.md)의 회색조 캐시와 표본 시각, 전체 사진 해시·검출 상자·자동 위치·3화면 관측과 CNRPark-EXT 위치 참조. 공개 차량 상자는 동일 자료의 MetaPKLot 보관본에 있는 annotations/original/cars/CNRPark-EXT가 필요하다.
- [EB01](../evidence_bridge/README.md)의 T 연결 원장, [PA01](../persistence_audit/README.md)의 고정 R(기존 H) 시계열과 현장 과거 비교 자료, 두 검수표는 읽기 전용이다. 촬영 원본이나 개인 자료를 업로드하지 않는다.
- CE_HOME은 선행 연구 캐시들의 상위 폴더(기본 LOCALAPPDATA), EVIDENCE_CNR은 공개 CNRPark-EXT 사진 폴더다. CE_WORK는 모든 Git 체크아웃 외부의 비공개 출력 폴더다. 기존 로그가 있다면 새 실험에 빈 폴더를 지정한다. 공유 파일명으로 우발적으로 덮어쓰지 않는다. Python 소켓 연결은 분석 중 차단한다.

```powershell
python -B crossview_evidence/ce_field.py fit
python -B crossview_evidence/ce_field.py hold
python -B crossview_evidence/ce_field.py control
python -B crossview_evidence/ce_public.py

python -B crossview_evidence/ce_diag.py fit
python -B crossview_evidence/ce_diag.py score
python -B crossview_evidence/ce_score.py site
python -B crossview_evidence/ce_score.py public
python -B crossview_evidence/ce_audit.py
python -B crossview_evidence/ce_publish.py
```

각 줄은 별도 프로세스다. 각 명령이 성공했는지 확인한 다음 넘어간다. 정답을 읽는 두 채점은 반드시 분리한다. 출력은 CE_WORK에만 쓴다. 마지막 명령은 고정된 입력·코드·집계와 공개본의 바이트 일치를 확인한다. 해시에는 사용한 파일 내용과 부동소수점 결과가 반영되므로 환경이 달라지면 개별 값과 코드부터 대조한다. `ce_publish.py --write`는 숫자로 제한한 집계를 보고서에 게시하는 제작 옵션이다. 검수표에 새 제출이 있으면 자동으로 예전 검증과 섞지 않는다.

## 파일별 책임

|파일|역할|
|---|---|
|ce_io.py, change.py|저장소 외부의 입력·결과 해시, 변화 강도, 쌍방 차순위, 지지 구간|
|ce_field.py|두 표본 주기와 시차 탐색, 개발 후보 고정, 후반 순환 이동 대조, 합성 검증|
|ce_public.py|앞 15일 영상만 해독, T/X/N/O/L/G의 뒤 8일 수량·위치 그래프 고정|
|ce_diag.py|공통 영상 변동을 방해 요인으로 분리한 보충 실험|
|ce_score.py|기존 기록·공개 번호·차량 상자와 대조, 구성별·시간별 수치|
|ce_audit.py|별도 집합 병합, 오차 분해, 미확인 차감과 신규 일치의 관계|
|ce_publish.py, check_bundle.py|검증한 숫자만 공개, 분모·합계·링크·해시 검사|
|render.py, test_ce.py|합성·집계 화면, 재생 검증, 단위시험|

**제한:** 이 실험의 표본은 서로 사진을 공유하고, 날짜를 이동한 대조도 완전한 무작위 독립 표본이 아니다. 시계 상관이 큰 칸을 물리적 대응점으로 확정하거나, 대상이 같은 자동차라고 단정해 시설 합계에서 빼면 안 된다.
