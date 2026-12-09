# 로컬 재현

기반 커밋은 `cd9144f`이다. 현장 영상과 차량 단위 판정 파일은 승인된 로컬 경로에서 사용한다. 상세 관찰 결과와 비교는 `%LOCALAPPDATA%/ParkingDirectCount`에 보존했다.

| 로컬 입력 | 역할 |
|---|---|
| R83 `reality-view/*/cctv.mp4` | 480×270, 2 FPS, 카메라당 2,461프레임 |
| 원본 영상과 R77 `metrics.json` | 모니터 원본에서 상세 5 Hz 프레임을 추출 |
| `direct-count-sealed.json` | 124시점의 직접 계수, 가능한 대응, 점추정과 판단 불가 구분 |
| R82 `full-v8m`과 R84 `replay` | 기존 검출 및 추적 비교와 과거 기반 이동 판정 |
| 모델 가중치 `yolov8m.pt` | 확대 보조 검출. 해시는 게시 지표에 기록 |
| 역사 `sample_ground_truth.csv` | 봉인 검증 이후 평가 전용 |

저장소 루트의 PowerShell에서 실행한다. 로컬 원본 영상 경로는 `$video`, R77 모니터 보정 지표 경로는 `$monitor`, 역사 CSV 경로는 `$history`, YOLO 가중치 경로는 `$weights`로 지정해 사용한다. Python, OpenCV, NumPy, Matplotlib, CUDA PyTorch, Ultralytics와 FFmpeg가 필요하다. 5 Hz 근거 프레임 추출은 CUDA 디코드가 가능한 원본 영상으로 확인했다.

```powershell
$study = "parking_reality_view/study-direct-count"
$public = "parking_reality_view/reports/parking-direct-count"
$cache = "$env:LOCALAPPDATA"
$local = "$cache/ParkingDirectCount"
$panels = "$cache/ParkingRealityView83/reality-view"
$archive = "$cache/ParkingRealityView82/full-v8m"

python "$study/prepare.py" $panels "$local/sheets"
python parking_reality_view/study-direct-observation/details.py $video $monitor "$local/detail-windows.json" "$local/dense"
$env:YOLO_CONFIG_DIR = "$local/yolo-config"
$env:YOLO_OFFLINE = "true"
python "$study/recheck.py" $panels $archive $weights "$local/recheck-local.json"
python "$study/score.py" "$local/direct-count-sealed.json" $history $cache $local $public --seed 18 --recheck "$local/recheck-local.json"
python "$study/media.py" $local $public
```

판정 JSON은 이미지를 직접 세어 기록했다. 재현 명령은 Work의 원본 판정을 새로 생성하지 않고 SHA-256으로 동일성을 확인한다. 현재 시점의 2 FPS 패널 번호는 초 × 2다. 확대 재검출의 추가 후보는 현재와 바로 이전 패널에 같은 위치의 차체 후보가 있는 경우에 한한다. 점유 추정과 고유 수 점추정은 서로 다른 역사 열로 채점한다. 18대 초기값의 수준 오차 계산에서는 최초 시점을 제외한다. 전체 차분은 최초 변화 구간부터 평가한다.

`viewer-local.html`은 봉인 판정과 패널 이미지를 같은 시각으로 확인할 수 있다. `historical-comparison-local.json`에는 14개 고유 수 및 6개 점유면 변화 구간의 사후 대조가 있다. 공개 MP4는 측정된 집계 지표의 그래프 3장을 보여준다. CCTV 원본과 상세 판정을 포함하지 않는다.
