# 번외 증감 카운터 재현 방법

독립 분기 기준은 연구 86 `fade74d`, 사전 기준은 `a01928e`다. Windows Python 환경에 NumPy, OpenCV, matplotlib, psutil, websocket-client, Chrome과 FFmpeg가 필요하다. 연구 82의 동결 전체 검출, 연구 83의 로컬 CCTV 패널, 연구 86의 이벤트 재생과 모니터 자동 분리 JSON을 준비한다.

`$Root`는 개인 PC의 저장소 밖 출력 폴더, `$Report`는 게시 준비 폴더다. `$HistoryCsv`에는 최초 행과 사후 평가 집계가 들어 있으며, 첫 2줄만 별도로 읽어 숫자 하나를 추론에 전달한다.

```powershell
$Base = "$PWD/parking_reality_view"
$Code = "$Base/study-delta"
$env:PYTHONPATH = (@($Base) + (79..86 | ForEach-Object { "$Base/study$_" })) -join ';'
New-Item -ItemType Directory -Force $Root,$Report | Out-Null
$Seed = [int]((Get-Content $HistoryCsv -TotalCount 2 | ConvertFrom-Csv).ground_truth_unique_vehicle_count)
& $Py "$Code/field.py" $Seed $R82 $R86 "$Root/field"
& $Py "$Code/evaluate.py" "$Root/field" $HistoryCsv "$Report/metrics.json"
& $Py "$Code/deliver.py" $Root $R83 $Report
& $Py "$Code/browser.py" $Root $Report $Chrome
& $Py "$Base/study86/batch86.py" $OriginalVideo $MonitorJson $YoloV8m $R82 "$Root/fresh-detector" --configs '12:16'
& $Py "$Code/verify.py" $Root $Report
```

- `viewer/index.html`에는 CCTV 원본 패널 세 개와 비교 UI가 있다. 공개 `test-ui.html`에는 원본 없이 집계 결과만 들어 있다.
- `cases/index.html`은 검증되지 않은 9개 화면 경계 후보의 실제 전후 영상 검수용이다. 이 폴더, 로컬 영상, 전체 예측 로그는 게시하지 않는다.
- 이벤트 카운터의 재시작은 원자적 체크포인트 파일을 사용한다. 동일 사건 패킷 재수신은 토큰으로 차단한다. 새로운 토큰으로 잘못 발급된 동일 차량 사건은 합성에서 별도의 실패로 보존했다.
- 실제 경계를 검증하기 전에는 `verified_gate_ids`를 추가하지 않는다. 단기 추적과 경계 판정 모듈은 합성 경계로 독립 검증한다.
