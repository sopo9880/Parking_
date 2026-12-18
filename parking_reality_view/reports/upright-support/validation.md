# 참조 및 재현
출발 315e436, 사전계획 8c1ed9d. 원저자 배포 [SegNet/CamVid](https://github.com/alexgkendall/SegNet-Tutorial/tree/bb68b64e72cb004b3ed927fee0f5624dd8097498/CamVid) test 233장의 참조 클래스 2=Pole. 입력은 RGC01에서 봉인한 [SegFormer-B2 ADE](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512) 전체 클래스 지도를 SHA로 매장 검증하고 재사용했다. 모델 또는 원본을 재배포하지 않았다. CamVid의 야외 도로와 실사용 주차장은 다르며 픽셀은 독립 현장이 아니다.

봉인 f8ca33ab169d4cbec9b49e0fbfd3dc4e3f2f361173dd5199f26886450088267e. 모든 입력을 봉인한 뒤 정답 조회. 주 추출은 OpenCV 8연결, 독립 코드는 SciPy 연결성·행 순회로 422개 가로등 성분 전체에서 같은 추가 마스크 8,420픽셀을 얻었다. 40,262,400픽셀·4방법의 행렬 일치, 오류 0. 형상/동수 대조 시험 8개 및 합성 시연 200프레임. python -B parking_reality_view/upright_support/verify.py. 실사용 3 CCTV나 Jetson 결과는 없다.
