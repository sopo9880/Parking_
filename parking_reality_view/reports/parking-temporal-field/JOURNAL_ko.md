# 현대 주차장 시간 구간 추적 연구 일지

기준 커밋은 `cfaef44`이며 연구 브랜치는 `research/parking-temporal-field`다. 운영 main과 이전 연구는 별도로 보존했다.

| 단계 | 입력과 설정 | 결과와 다음 판단 |
|---|---|---|
| 1 · 비교 정의 | 봉인된 같은 현장 YOLOv8m 960 캐시, 2·5 FPS, 감지 노드를 처음부터 연결 | 역사 시각에서 두 FPS 검출이 같은 레코드를 사용한다. 경로 품질과 직접 계수 성능을 분리했다. |
| 2 · 전체 현장 재생 | 프레임별, 기본 윈도우, 운동 근거 윈도우, 전체 오프라인. 2,461·6,151시각 | 윈도우가 경로 수를 줄였으나 실제 동일 차량 여부는 미검증이다. 이동 방향과 CCTV 중첩을 함께 지지하는 시설 증감 후보는 없었다. |
| 3 · 계수 실패 분석 | 봉인 경로와 과거 124개 표본의 사후 채점 | 원시 상대 계수는 무변화 109구간 중 85구간에서 바뀌었다. 검출 변동 시간을 확인하기 위해 과거 3초 관측의 지속성을 별도 실험에 도입했다. |
| 4 · 인과적 2차 계수 | 후행 3초 중앙값, 3초 지속, 최근 국소 이동 근거. 추론 중 역사 정답 사용 없음 | 2 FPS MAE 0.545, 정확 증감 0/14, 후반부 MAE 1.244다. 5 FPS에서는 같은 규칙이 악화됐다. 운영에 적합한 증감 근거는 확보되지 않았다. |
| 5 · 제한 원본 진단 | 5 FPS 그래프에서 상호 분리된 이동 공백 6개 자동 선택. 로컬 10 FPS 추출, 78시각 | 보간 위치와 겹치는 탐색용 검출 11개 중 9개는 추가 시각에서 나왔다. 같은 시각에서 추가 복구 0개다. 전 영상 재검출이나 역사 수량에 맞춘 임계값 변경의 근거가 없다. |
| 6 · 검증과 보관 | 일대일 연결, 인과 시각, 중단 전후 동일성을 검사 | 합성 로직 검사 3개 통과. 실제 차량별 ID, 외부 집계 경계, Jetson 실시간 성능은 미검증이다. |

다음 연구의 병목은 검출기의 점수 임계값보다 **차량 수준의 실제 출입 방향과 같은 시설 관측 범위를 증명할 수 있는 근거**다. 현재 화면에서 시각을 늘리면 일부 공백 안에서 검출을 더 확보할 수 있지만, 그 차량이 이후 다른 CCTV로 이동했는지 시설 밖으로 나갔는지는 확인되지 않았다.

## 로컬 재개

현장 자료 폴더 아래 `temporal-field`에 단계별 결과가 있다. 공개판은 연구 코드와 집계만 버전 관리한다.

- `2fps/`, `5fps/`는 카메라별 그래프와 이동 사건을 저장한다. `session.json`에서 입력·코드·프로토콜 해시를 확인한다. 약 60초 영상 시각마다 처리 커서, 확정 링크와 마지막 확정 범위가 체크포인트에 저장된다. 완료된 카메라·모드는 같은 입력으로 다시 호출하면 건너뛴다.
- `inference.json`·`inference-seal.json`은 기본 추론의 봉인이고, `stability.json`·`stability-seal.json`은 별도의 인과적 2차 계수 봉인이다. 경로 파일은 민감한 영상 위치와 시각이 있어 로컬에 둔다.
- `field-metrics.json`은 초기 채점이다. `field-metrics-v2.json`은 2차 계수를 포함한 최종 채점이고, `dense/metrics.json`은 원본 GPU 진단 결과다. 미추적 실제 차량과 확인된 카메라 중복의 개별 정답은 포함되어 있지 않다.
- 이어서 실행할 때는 현재와 동일한 코드 해시를 사용한다. 설정이나 코드를 바꾼 재시험은 새 출력 폴더에서 실행하고 이전 봉인 파일을 덮어쓰지 않는다.

## 재현 명령

Python OpenCV·SciPy·NumPy·psutil·Matplotlib과 GPU 진단에 FFmpeg CUDA/P010·PyTorch·Ultralytics가 필요하다. 원본, 역사 CSV, 모니터 JSON 및 가중치에는 승인된 로컬 경로를 사용한다.

```text
python parking_reality_view/study-temporal-field/test_temporal.py
python parking_reality_view/study-temporal-field/run_field.py <aisle 캐시> <출력>/2fps 2
python parking_reality_view/study-temporal-field/run_field.py <aisle 캐시> <출력>/5fps 5
python parking_reality_view/study-temporal-field/assemble.py <출력> <출력>/inference.json
python parking_reality_view/study-temporal-field/stabilize.py <aisle 캐시> <출력>/inference.json <출력>/stability.json
python parking_reality_view/study-temporal-field/score.py <출력>/inference.json <역사 CSV> <로컬 연구 루트> <출력>/field-metrics-v2.json --stability <출력>/stability.json
python parking_reality_view/study-temporal-field/dense_probe.py <출력>/inference.json <aisle 캐시> <원본> <모니터 JSON> <YOLOv8m 가중치> <출력>/dense
python parking_reality_view/study-temporal-field/publish.py <출력> parking_reality_view/reports/parking-temporal-field
```
