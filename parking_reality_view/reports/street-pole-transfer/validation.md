# 출처 및 검산
사전계획 1685da1, 기준 90ed8c8. [SegNet/CamVid 원저자 자료](https://github.com/alexgkendall/SegNet-Tutorial/tree/bb68b64e72cb004b3ed927fee0f5624dd8097498/CamVid) 및 [도로 학습 모델](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024/tree/21b3847fae21ddee674abd31129307b6a1235bd9). 클래스 Pole은 CamVid 2, Cityscapes 5. 입력을 512와 1024로 각각 명시했다. 334장 각각 두 번, 추가 재현을 제외하고 668회 추론. 두 조건 실행 순서를 매 사진 바꾸었고 집합별 첫 사진을 시간 수치에서 제외했다. 시간은 연구 PC의 전처리·GPU 추론·보간·결과 회수이며 서비스 종단 또는 Jetson 수치가 아니다.

제작자 [SegFormer 라이선스](https://github.com/NVlabs/SegFormer/blob/master/LICENSE)를 따르는 공개 체크포인트를 로컬 실험에만 사용. 가중치 SHA256 027ed78d8ff9c535df5a66361c92b9673cca3cb923cbeb8c5802385b6b93194c와 코드 없는 상태사전 로딩을 확인했다. 원본·사진별 마스크·가중치·학습 사진은 새 브랜치에 없다. 모델 다운로드만 수행했으며 입력 사진은 외부에 전송하지 않았다.

예측 봉인 9cb0537767a3b4b6e7ab2192c22ac46600a8f433562d015bc2aba865b0cb126f. 원본 자료의 파일 지문을 확인하고 두 집합 봉인 뒤 채점했다. 독립 픽셀 히스토그램은 57,715,200픽셀 × 4방법 = 230,860,800개 판정에서 일치. 각 집합 첫·중간·마지막 원본(6장) 두 해상도 재추론, 12개 마스크 전부 일치. python -B parking_reality_view/street_pole_transfer/verify.py 로 8개 단위시험, SHA와 합성 영상 200프레임을 점검한다.
