# 머신러닝·딥러닝 기초

『핸즈온 머신러닝』으로 돌아가기 전에 쉬운 책으로 기초를 다지는 노트다. 최종 목표는 추천 시스템(RecBole 모델)을 이해하고 구현하는 것이다.

## 전체 순서

| 단계 | 할 일 | 범위 | 진도 |
|---|---|---|---|
| 1 | [데싸노트의 실전에서 통하는 머신러닝](#1-데싸노트) | 1장, 4~13장 | 11 / 11 |
| 2 | [핸즈온 1부 복습](#2-핸즈온-1부-복습) | 1~8장 | 1 / 8 |
| 3 | [텐초의 파이토치 딥러닝 특강](#3-텐초-파이토치) | 1~6장 → 10장 → 11장 | 8 / 8 |
| 4 | [핸즈온](../study/README.md) 2부 복습 | 9장부터 | ⬜ |
| 5 | [머신러닝·딥러닝 문제해결 전략](#5-문제해결-전략) | 6~9장 중 대회 하나 | ⬜ |

✅ 정리 완료 · ⬜ 예정

## 1. 데싸노트

2장(파이썬 기초)과 3장(판다스와 넘파이)은 건너뛴다.

| 장 | 주제 | 노트 | 실습 | 이어지는 핸즈온 | 상태 |
|---|---|---|---|---|---|
| 1 | 한눈에 살펴보는 머신러닝: 큰 그림 잡기 | [노트](01_dessanote/01_ml_overview.md) | [노트북](01_dessanote/01_ml_overview.ipynb) | [1장](../study/01_the_machine_learning_landscape.md) | ✅ |
| 4 | 선형 회귀: 보험료 예측 | [노트](01_dessanote/04_linear_regression.md) | [노트북](01_dessanote/04_linear_regression.ipynb) | [2장](../study/02_end_to_end_machine_learning_project.md) · [4장](../study/04_training_linear_models.md) | ✅ |
| 5 | 로지스틱 회귀: 타이타닉 생존자 예측 | [노트](01_dessanote/05_logistic_regression.md) | [노트북](01_dessanote/05_logistic_regression.ipynb) | [3장](../study/03_classification.md) · [4장](../study/04_training_linear_models.md) | ✅ |
| 6 | K-최근접 이웃(KNN): 와인 등급 예측 | [노트](01_dessanote/06_knn.md) | [노트북](01_dessanote/06_knn.ipynb) | [1장](../study/01_the_machine_learning_landscape.md) | ✅ |
| 7 | 나이브 베이즈: 스팸 여부 판단 | [노트](01_dessanote/07_naive_bayes.md) | [노트북](01_dessanote/07_naive_bayes.ipynb) | [3장 스팸 분류기](../study/03_classification.md#8-4-스팸-분류기) | ✅ |
| 8 | 결정 트리: 연봉 예측 | [노트](01_dessanote/08_decision_tree.md) | [노트북](01_dessanote/08_decision_tree.ipynb) | [5장](../study/05_decision_trees.md) | ✅ |
| 9 | 랜덤 포레스트: 중고차 가격 예측 | [노트](01_dessanote/09_random_forest.md) | [노트북](01_dessanote/09_random_forest.ipynb) | [6장](../study/06_ensemble_learning_and_random_forests.md) | ✅ |
| 10 | XGBoost: 커플 성사 여부 예측 | [노트](01_dessanote/10_xgboost.md) | [노트북](01_dessanote/10_xgboost.ipynb) | [6장](../study/06_ensemble_learning_and_random_forests.md) | ✅ |
| 11 | LightGBM: 이상거래 예측 | [노트](01_dessanote/11_lightgbm.md) | [노트북](01_dessanote/11_lightgbm.ipynb) | [6장](../study/06_ensemble_learning_and_random_forests.md) | ✅ |
| 12 | K-평균 군집화: 비슷한 속성끼리 분류 | [노트](01_dessanote/12_kmeans.md) | [노트북](01_dessanote/12_kmeans.ipynb) | [8장](../study/08_unsupervised_learning.md) | ✅ |
| 13 | 주성분 분석(PCA): 차원 축소 | [노트](01_dessanote/13_pca.md) | [노트북](01_dessanote/13_pca.ipynb) | [7장](../study/07_dimensionality_reduction.md) | ✅ |

## 2. 핸즈온 1부 복습

기초 노트와 같은 형식(실습 → 원리 → 셀프 테스트)으로 다듬고, 코랩 노트북을 붙인다.

| 장 | 주제 | 노트 | 실습 | 이어지는 기초 노트 | 상태 |
|---|---|---|---|---|---|
| 1 | 한눈에 보는 머신러닝 | [노트](../study/01_the_machine_learning_landscape.md) | [노트북](../study/01_the_machine_learning_landscape.ipynb) | [데싸 1장](01_dessanote/01_ml_overview.md) · [4장](01_dessanote/04_linear_regression.md) · [6장](01_dessanote/06_knn.md) | ✅ |
| 2 | 머신러닝 프로젝트 처음부터 끝까지 | [노트](../study/02_end_to_end_machine_learning_project.md) | — | [데싸 4장](01_dessanote/04_linear_regression.md) | ⬜ |
| 3 | 분류 | [노트](../study/03_classification.md) | — | [데싸 5장](01_dessanote/05_logistic_regression.md) · [7장](01_dessanote/07_naive_bayes.md) | ⬜ |
| 4 | 모델 훈련 | [노트](../study/04_training_linear_models.md) | — | [데싸 4장](01_dessanote/04_linear_regression.md) · [5장](01_dessanote/05_logistic_regression.md) | ⬜ |
| 5 | 결정 트리 | [노트](../study/05_decision_trees.md) | — | [데싸 8장](01_dessanote/08_decision_tree.md) | ⬜ |
| 6 | 앙상블 학습과 랜덤 포레스트 | [노트](../study/06_ensemble_learning_and_random_forests.md) | — | [데싸 9장](01_dessanote/09_random_forest.md) · [10장](01_dessanote/10_xgboost.md) · [11장](01_dessanote/11_lightgbm.md) | ⬜ |
| 7 | 차원 축소 | [노트](../study/07_dimensionality_reduction.md) | — | [데싸 13장](01_dessanote/13_pca.md) | ⬜ |
| 8 | 비지도 학습 | [노트](../study/08_unsupervised_learning.md) | — | [데싸 12장](01_dessanote/12_kmeans.md) | ⬜ |

## 3. 텐초 파이토치

7~9장과 12~15장은 선택이다.

| 장 | 주제 | 노트 | 실습 | 이어지는 핸즈온 | 상태 |
|---|---|---|---|---|---|
| 1 | 딥러닝 한눈에 살펴보기 | [노트](02_tencho/01_deep_learning_overview.md) | [노트북](02_tencho/01_deep_learning_overview.ipynb) | [1장](../study/01_the_machine_learning_landscape.md) · [10장](../study/10_neural_nets_with_pytorch.md) | ✅ |
| 2 | 인공 신경망 ANN 이해하기 | [노트](02_tencho/02_artificial_neural_network.md) | [노트북](02_tencho/02_artificial_neural_network.ipynb) | [9장](../study/09_artificial_neural_networks.md) | ✅ |
| 3 | 간단한 신경망 만들기 | [노트](02_tencho/03_simple_neural_network.md) | [노트북](02_tencho/03_simple_neural_network.ipynb) | [10장](../study/10_neural_nets_with_pytorch.md) | ✅ |
| 4 | 사진 분류하기: CNN과 VGG | [노트](02_tencho/04_cnn_vgg.md) | [노트북](02_tencho/04_cnn_vgg.ipynb) | [12장](../study/12_deep_computer_vision_with_cnns.md) | ✅ |
| 5 | ResNet 만들기 | [노트](02_tencho/05_resnet.md) | [노트북](02_tencho/05_resnet.ipynb) | [11장](../study/11_training_deep_neural_networks.md) · [12장](../study/12_deep_computer_vision_with_cnns.md) | ✅ |
| 6 | 넷플릭스 주가 예측하기: RNN | [노트](02_tencho/06_rnn.md) | [노트북](02_tencho/06_rnn.ipynb) | [13장](../study/13_processing_sequences_using_rnns_and_cnns.md) | ✅ |
| 10 | 글쓰는 인공지능: LSTM 텍스트 생성 | [노트](02_tencho/10_lstm.md) | [노트북](02_tencho/10_lstm.ipynb) | [13장](../study/13_processing_sequences_using_rnns_and_cnns.md) · [14장](../study/14_nlp_with_rnns_and_attention.md) | ✅ |
| 11 | 직접 만드는 번역기: 어텐션 기계 번역 | [노트](02_tencho/11_attention.md) | [노트북](02_tencho/11_attention.ipynb) | [14장](../study/14_nlp_with_rnns_and_attention.md) · [15장](../study/15_transformers_for_nlp_and_chatbots.md) | ✅ |

## 5. 문제해결 전략

아래 대회 중 하나를 골라 끝까지 한다.

| 장 | 대회 | 상태 |
|---|---|---|
| 6 | 자전거 대여 수요 예측 | ⬜ |
| 7 | 범주형 데이터 이진분류 | ⬜ |
| 8 | 안전 운전자 예측 | ⬜ |
| 9 | 향후 판매량 예측 | ⬜ |

## 막힐 때 참고: 머신러닝 데이터 전처리 입문

순서에는 넣지 않는다. 전처리에서 막힐 때만 펼친다.

| 장 | 이럴 때 |
|---|---|
| 3·4 | 표 형태(정형) 데이터 전처리에서 막힐 때 |
| 6 | 시계열 데이터 전처리에서 막힐 때 |

## 폴더

| 폴더 | 내용 |
|---|---|
| `01_dessanote/` | 데싸노트의 실전에서 통하는 머신러닝 |
| `02_tencho/` | 텐초의 파이토치 딥러닝 특강 |
| `03_preprocessing/` | 머신러닝 데이터 전처리 입문 |
| `04_kaggle/` | 머신러닝·딥러닝 문제해결 전략 |

노트(`.md`)는 읽는 용도, 노트북(`.ipynb`)은 코랩에서 직접 돌려 보는 용도다.
