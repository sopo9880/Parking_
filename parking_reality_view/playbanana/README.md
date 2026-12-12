# 주차장 상대 깊이 실험 실행법

[실험 보고서](../reports/playbanana/README.md) · Windows 연구 PC 전용. 현장 캐시와 모델 파일은 배포하지 않는다.

## 저장된 결과 보기

Start_View.bat을 실행하고 [로컬 뷰어](http://127.0.0.1:8786/)에서 재생한다. 같은 PC에 기존 미디어와 출력 폴더가 필요하다. 드래그로 회전, Shift와 드래그로 이동, 휠로 확대한다. 세 화면 병렬 또는 개별 카메라를 선택한다. B와 F, 메시와 점, 법선과 배경 등을 전환할 수 있다. B의 연결면은 비교를 위해 F의 유효 메시를 공유한다. 카메라별 원점과 시야는 상대 좌표다. 공통 공간은 검증 전까지 제공하지 않는다. 종료는 서버 창에서 Ctrl+C로 한다.

## 재현

기존 연구 Python 환경과 CUDA 지원 PyTorch 2.11.0+cu128, OpenCV, NumPy, psutil을 사용했다. 별도 시연 환경은 Python 3.12, Playwright, Edge, FFmpeg다. 아래 명령은 이 폴더에서 실행한다. $py에는 기존 연구 Python 실행 파일 경로를 지정한다. 외부에서 내려받는 것은 코드와 가중치뿐이다. [DSINE 사용 조건](https://github.com/baegwangbin/DSINE/blob/ef0c2afa32b4dd19cb8ca4567c652802cd92591c/LICENSE)을 확인한 뒤 비상업 연구 범위에서만 사용한다.

```powershell
$base = $env:LOCALAPPDATA
$net = "$base/PRVDSINE"
# 최초 설치 시에만
git clone https://github.com/baegwangbin/DSINE.git $net
git -C $net checkout ef0c2afa32b4dd19cb8ca4567c652802cd92591c
curl.exe -L --fail https://huggingface.co/camenduru/DSINE/resolve/main/dsine.pt -o "$net/dsine.pt"
if ((Get-FileHash "$net/dsine.pt").Hash -ne "629472C66EA9EC83BAB6BA7C957AD7D983BB9C91063A54AD74FF5B8229CBF22F") {throw "Weight mismatch"}
& $py -m pip install --target $net --no-deps geffnet
```

필요한 로컬 입력은 아래와 같다. 기존 검증 프로그램의 답변이나 주차면 수동 설정은 읽지 않는다.

- ParkingHumanValidation/media 아래 top_left, bottom_left, bottom_right MP4. 864×486 보정 패널, 2 FPS.
- ParkingMovingCount/aisle 아래 detections.jsonl과 2fps_causal.json.
- ParkingRealityView78/results/dev 및 analysis 아래 개발·검증 관측 파일, 배경, 구조 마스크.
- ParkingRealityView80/shared-disjoint/shared.json 및 kitti 아래 images와 data_object_calib.zip, data_object_label_2.zip.

```powershell
& $py background.py
& $py experiment.py
& $py diagnose.py
& $py support_check.py
py -3 serve.py
# 별도 창에서 브라우저 자동 시험 및 녹화
py -3.12 demo.py
```

재실행 시 LOCALAPPDATA/ParkingBanana의 동명 출력은 교체된다. 서버는 127.0.0.1에만 바인딩하고 기존 영상 파일은 같은 볼륨의 하드링크로 읽는다. 해당 폴더는 공유·업로드하지 않는다. 로컬 원본과 연구 캐시 없이 공개 코드만으로 현장 수치를 재생성할 수 없다.

각 패널의 dev1·dev2 NPZ에는 B~F 깊이, 법선, 내부 파라미터, 가시성, 경계와 분류가 있다. support.npz는 픽셀별 채택 프레임 및 관측 횟수다. F.obj는 면 포함, B.obj는 비교 정점만, PLY는 F 점군이다. 영상과 궤적은 2D이며 3D 구조는 오프라인 고정 추정이다. PlayBanana3의 MIT 고지를 [여기](LICENSE-PlayBanana3.txt)에 보존했다.
