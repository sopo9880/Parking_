# 역사 정답 활용 입출차 평가 재현

입출차 엔진은 커밋 `5bb5f3e`에서 동결 상태로 가져왔다. 이번 실행은 현장 검증 준비 커밋 `d3c62e4`에서 분리했으며 사전 평가 설정은 `4a53dca`에 있다. 알고리즘과 임계값 파일은 그대로 사용한다.

Windows에서 CUDA, PyTorch, OpenCV, Ultralytics, SciPy, matplotlib, psutil, FFmpeg가 필요하다. 준비 입력은 로컬 원본 영상, 연구 77 패널 보정 JSON, 동결 YOLOv8n-seg 가중치, 연구 82·84·86 기록, 연구 76의 설정형 재생 아카이브, 역사 CSV와 오래된 사람 주석 자료 루트다. `$Out`에 영상 기반 중간 데이터를 잠시 보관한다. `$Report`에는 익명 결과만 기록한다.

```powershell
$Base = "$PWD/parking_reality_view"
$Code = "$Base/study-historical-events"
$env:PYTHONPATH = (@($Base,"$Base/study-delta","$Base/study-event-evidence") + (79..86 | ForEach-Object { "$Base/study$_" })) -join ';'
New-Item -ItemType Directory -Force $Out,$Report | Out-Null
$Initial = [int]((Get-Content $HistoryCsv -TotalCount 2 | ConvertFrom-Csv).ground_truth_unique_vehicle_count)
& $Py "$Code/capture.py" $OriginalVideo $MonitorJson $YoloV8nSeg "$Out/native"
& $Py "$Code/causal.py" $Initial "$Out/native" "$Out/causal"
& $Py "$Code/score.py" "$Out/native" "$Out/causal" $HistoryCsv $PriorReviewRoot $R82 $R84 $R86 $R76Archive "$Report/metrics.json"
& $Py "$Code/charts.py" "$Out/causal" $Report
```

- 영상의 현재 시각 세 패널만 함께 검출한다. 2·5·10 FPS에 같은 10 FPS 관측 배열을 사용한다.
- 각 10초 구간 끝을 기준으로 12초 입력 방식과 구간 시작보다 30초 앞에서 초기화하는 방식을 적용한다. 둘 다 현재 과거 입력으로만 상태를 만든다. 영상 시작 근처 세 구간은 30초 사전 관측이 짧고, 별도 완전 사전 관측 비교에서 제외한다.
- 역사 CSV는 정수 한 개를 얻기 위해 최초 행까지만 읽고, 나머지 정답 및 주차면 주석은 SHA-256으로 검출·사건 출력을 확인한 뒤 사후 채점에서 읽는다.
- 기존 55개 블라인드 자료는 건드리지 않는다. 55개 자료의 추가 판정은 이번 재현에 필요하지 않다.
- `detect.jsonl`, `grays.npy` 및 사례별 내부 로그는 GitHub 게시에서 제외한다.
