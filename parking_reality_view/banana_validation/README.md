# 상대 깊이 검증 실행법

기준 [1603f74](https://github.com/sopo9880/Parking_/commit/1603f74c6b756b926e6cf0b5b06a8c50e2286cac) 위에 추가한 검증 도구다. [기존 실행법](../playbanana/README.md)에 따라 연구 78·80 및 ParkingBanana 결과를 먼저 준비한다. 기존 코드와 캐시는 읽기만 한다. [결과 보고서](../reports/banana-validation/README.md)

Windows 연구 환경에서 CUDA Python, 기존 ParkingRealityView77/venv의 transformers 4.57.6 및 tqdm, 기존 HF Depth Anything V2 Small 캐시, PRVDSINE과 가중치를 사용한다. DSINE은 비상업 연구 범위에서만 사용한다. 외부 코드와 데이터는 아래처럼 미리 준비하고 현장 계산은 로컬에서 수행한다. XFeat 코드는 저장소에 포함하지 않는다. 아래 $py는 이전 GPU 가상환경의 python.exe 경로다.

```powershell
$base=$env:LOCALAPPDATA
git clone https://github.com/verlab/accelerated_features.git "$base/PRVXFeat"
git -C "$base/PRVXFeat" checkout e92685f57f8318b18725c5c8c0bd28c7fe188d9a
curl.exe -fLsS https://github.com/isl-org/open3d_downloads/releases/download/20220301-data/SampleRedwoodRGBDImages.zip -o "$base/PRVredwood.zip"
if ((Get-FileHash "$base/PRVredwood.zip").Hash -ne '4F161BA04D81CBE628FC69DAC20552749F1B255B0090FE51C766E5D02355937B') {throw 'Archive mismatch'}
$env:HF_HUB_OFFLINE=1
$env:OPENBLAS_NUM_THREADS=1
& $py truth.py
& $py field.py
& $py background_check.py
& $py match.py
& $py isolate.py
py -3 serve.py
# 별도 창에서 Edge, Playwright와 FFmpeg로 실행
py -3.12 demo.py
py -3.12 publish.py
```

저장한 결과를 볼 때는 Start_View.bat만 사용한다. 포트 8787은 로컬 전용이다. LOCALAPPDATA/ParkingBananaValidation 아래 execution.png와 demo.mp4에는 현장 영상이 포함되므로 공유하지 않는다. publish.py는 허용한 집계 파일만 복사하며 별도 비교 페이지를 실제 실행해 공개용 녹화를 만든다. 이 페이지는 누구나 compare.html을 내려받아 브라우저로 열 수 있다.

뷰어의 맨 위는 2 FPS 영상, 중간은 기존 B와 F 메시다. 두 메시가 회전·이동·줌을 공유한다. 아래 메뉴는 지면 산포, 이전 및 이후 배경, 구조 분류, 법선 등을 바꾼다. 색상은 관측 기반이며 3D 표면은 추정이다. 차량은 영상 위에만 표시한다. 산포는 두 구간과 여섯 방법의 지면 좌표가 평균에서 떨어진 RMS 거리다. 짙은 남색은 지원되지 않는 영역이다. 0.3H 이상은 색상 상한이며 신뢰구간으로 해석하지 않는다.
