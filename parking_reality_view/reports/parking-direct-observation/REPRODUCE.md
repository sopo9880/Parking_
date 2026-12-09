# 로컬 재현

동결 입출차 엔진의 역사 정답 평가 커밋 `0ae8004`에서 독립 브랜치를 만들었다. 아래 작업에는 Python, NumPy, SciPy, OpenCV, Matplotlib, FFmpeg가 필요하다. 현장에서 검증한 원본 추출 명령은 FFmpeg의 CUDA 디코드와 P010 영상 경로를 사용한다. Chrome 및 Python `websocket-client`는 실행 화면과 MP4 캡처에 사용한다.

## 입력 경로

| 입력 | 역할 |
|---|---|
| 현장 원본 CCTV 모니터 영상과 연구 77 모니터 좌표 JSON | 실제 픽셀, 화면 자동 분리·원근 보정 결과 |
| `ParkingRealityView83/reality-view/<camera>/cctv.mp4` | 2 FPS 전체 장면 영상 차분 및 요약 |
| 로컬 `windows.json`, `dense.json`, `clips.json` | 영상 특징만으로 선별한 상세 검토 시점 |
| 로컬 `observation-sealed.json` | AI 영상 판정 25건과 SHA-256 검증 |
| `ParkingRealityView82/full-v8m/<camera>.jsonl` | 동결 YOLOv8m 960 직접 검출 |
| 연구 84 `replay`, 연구 86 `event-replay`, 동결 엔진 `ParkingHistoricalValidation/causal` | 기존 카운팅과 사건 진단 출력 |
| 역사 정답 CSV | 124행 사후 대조 전용 |

Windows PowerShell에서 저장소 루트 기준. `$video`, `$monitor`, `$history`, `$local`을 위의 로컬 경로로 지정한다. 실제 실행의 로컬 결과 디렉터리는 `%LOCALAPPDATA%/ParkingDirectObservation`이고 연구 캐시의 상위 경로는 `%LOCALAPPDATA%`다.

```powershell
$study = "parking_reality_view/study-direct-observation"
$public = "parking_reality_view/reports/parking-direct-observation"
$research = "$env:LOCALAPPDATA"
$chrome = "C:/Program Files/Google/Chrome/Application/chrome.exe"

python "$study/pixels.py" "$research/ParkingRealityView83" $local
python "$study/details.py" $video $monitor "$local/windows.json" "$local/coarse"
python "$study/details.py" $video $monitor "$local/dense.json" "$local/dense"
python "$study/local_video.py" $video $monitor "$local/clips.json" "$local/observed-clips-local.mp4"

python "$study/evaluate.py" "$local/observation-sealed.json" $research $history $local $public
python "$study/media.py" $local $public
python "$study/capture.py" $chrome "$public/viewer.html" "$local/chrome-public" "$public/viewer-execution.png" --movie "$public/viewer-demo.mp4"
python "$study/capture.py" $chrome "$local/viewer-local.html" "$local/chrome-local" "$local/viewer-local-execution.png"
```

`pixels.py`는 역사 정답과 검출 파일을 읽지 않는다. 상세 판정은 원본 영상의 연속 프레임을 실제로 확인해 작성했다. `evaluate.py`는 판정 해시가 고정값과 같은지 확인하고, 동결 검출열로 단기 후보를 만든 뒤 역사 CSV를 읽는다. 상세 판정 및 전체 자동 트랙은 로컬에 보존한다. 공개 디렉터리에 생성되는 그래프, HTML, 화면과 영상에는 원본 영상 픽셀을 삽입하지 않는다.

## 채점 및 실행 범위

- 10초 경계의 2 FPS 프레임은 `tick = second × 2`로 일치시킨다. 최초 시점은 초기값에 포함하고 MAE 등의 정확도 분모는 123으로 계산한다.
- 행동 후보의 시간 겹침은 같은 CCTV에서 판정 시작부터 판정 종료 후 4초 사이의 같은 종류 출력으로 센다. 10 FPS 보관 엔진은 사건 시간이 담긴 10초 구간으로 검사한다. 후보가 같은 차량에 속하는지는 별도 확인이 필요하다.
- 점유면 대조군의 시각 판정은 사후 관측을 포함한 오프라인 참고 실험이다. 정지가 이어지는 모습을 확인한 뒤 종료 시점을 기록했다. 단기 자동 추적은 해당 프레임까지의 검출만 사용한다.
- 접두 재생 확인에서는 동일 시점까지의 후보와 전체 재생에서 그 시점까지의 후보가 일치했다. 정지 차량을 검출열에서 제거한 시험은 위치 이탈 후보를 발행하지 않았다.
- 공개 시연은 연구 화면의 5개 사례 탭을 Chrome에서 캡처한 10초 영상이다. 로컬 원본 근거 편집본은 원본에서 뽑은 5 Hz 프레임을 25 FPS로 재생하는 72초 영상이다.

[게시 원칙](../../ARTIFACT_PUBLICATION_ko.md)
