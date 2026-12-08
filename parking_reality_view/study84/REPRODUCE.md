# 연구 84 재현

연구 84 Git 루트에서 연구 81~83의 보관 로컬 결과와 CUDA가 설치된 연구용 Python을 사용한다. 기존 결과를 변경하지 않도록 새 결과 디렉터리를 지정한다. `$source`는 동결 원본 MOV, `$weight`는 체크섬이 맞는 로컬 YOLOv8m 가중치, `$archive`는 연구 75~76의 보관 결과 폴더다.

```powershell
$code="parking_reality_view/study84"
$local=$env:LOCALAPPDATA
$r81="$local/ParkingRealityView81"; $r82="$local/ParkingRealityView82"; $r83="$local/ParkingRealityView83"
$out="$local/ParkingRealityView84-reproduce"
$py="D:/PRIVATE/venv/Scripts/python.exe"
$source="D:/PRIVATE/original.mov"
$weight="D:/PRIVATE/yolov8m.pt"
$labels="D:/PRIVATE/sample_ground_truth.csv"
$archive="D:/PRIVATE/autonomous_research"
$chrome="C:/Program Files/Google/Chrome/Application/chrome.exe"
$monitor="$local/ParkingRealityView77/study77-original/metrics.json"
$env:PYTHONPATH="$PWD/parking_reality_view;$PWD/parking_reality_view/study79;$PWD/parking_reality_view/study80;$PWD/parking_reality_view/study81;$PWD/parking_reality_view/study82;$PWD/parking_reality_view/study83;$r82/deps;$r83/deps"
$env:YOLO_OFFLINE="true"
$env:YOLO_CONFIG_DIR="$out/yolo-config"
New-Item -ItemType Directory -Force $out | Out-Null
& $py -B "$code/audit84.py" $out $r81 $r82 $r83 $labels
& $py -B "$code/batch84.py" $source $weight $monitor $out
& $py -B "$code/replay84.py" $r81 $r83 "$out/replay"
& $py -B "$code/stress84.py" $out $r82 $r83 "$out/stress"
& $py -B "$code/dropout84.py" $out $r81 $r83
& $py -B "$code/media84.py" $out $r83 "$out/viewer"
Copy-Item -LiteralPath "$r83/reality-view/review" -Destination "$out/viewer/review" -Recurse
& $py -B "$code/review84.py" $out $r83
& $py -B "$code/metrics84.py" $r83 $out
& $py -m pip install --target "$out/browser-deps" --no-deps websocket-client==1.9.0
$env:PYTHONPATH="$env:PYTHONPATH;$out/browser-deps"
& $py -B "$code/browser84.py" $out $r83 $chrome
& $py -B -m unittest discover -s $code -v
& $py -B "$code/publish84.py" $local $archive $out parking_reality_view/reports
```

`replay/<camera>/map-*.json`은 해당 관측 시각의 정확한 체크포인트다. `journal.json`과 각 checkpoint는 모드별 롤백과 변화 추적에 사용한다. `viewer/index.html`은 로컬 브라우저에서 직접 열고 평가용 동영상은 `viewer/review/intervals/index.html`에서 연다. 3D 영상은 원본 CCTV 프레임이나 얼굴·번호판 이미지를 게시하지 않도록 프로그램 시각화 영역을 잘라 GitHub로 내보낸다.
