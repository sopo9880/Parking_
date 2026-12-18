# VC01 재현
Python 3.12, OpenCV 4.13.0, NumPy. VM01의 동결 공개 영상 원본·예측 캐시 경로는 [VM01](../vehicle_masks/README.md)을 참조한다. 640폭의 회색 영상으로 시험. 직접 만든 배경 제외 마스크는 기존 차량 후보를 참고하지만 대상 프레임의 참 변환은 solve에 전달하지 않는다. VC01_STORE는 로컬 확인 전용 결과 폴더다.
1. 같은 디렉터리의 test_vc.py, check_source.py를 python -B로 실행한다.
2. bench.py로 모든 입력과 프레임별 추정 결과를 로컬에 고정한다. 원래 지문이 다르면 중단한다. GPU/모델 설치 불필요. 사전 고정 뒤 score.py → summarize.py.
3. timing.py의 CPU 합성 미시실험은 별도. demo.py는 합성 도식만 사용한다. verify.py는 원본 없이 집계·시험·전체 영상·체크섬을 확인한다.
기법: [OpenCV의 SIFT 설명](https://docs.opencv.org/4.x/da/df5/tutorial_py_sift_intro.html), [estimateAffinePartial2D 설명](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html). '전역'은 제한된 2D 유사변환을 뜻하며 카메라 포즈 복원·실제 노면 직교 좌표가 아니다.
