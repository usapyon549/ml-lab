# Seed Sensitivity in Transfer Learning

EuroSAT Datasetを用いて、転移学習における乱数シード（Random Seed）の違いが評価指標に与える影響を検証した実験。

ImageNet事前学習済みResNet50を使用し、データ分割などの条件を固定したうえでSeedを変更しながら複数回学習を行い、クラスごとのF1-scoreやMacro Average F1-scoreのばらつきを比較した。

## Overview

機械学習では、再現性を確保するためにRandom Seedを固定することが一般的に行われる。

一方、Seedを変更するとモデルの初期化などに違いが生じ、同じデータや学習条件であっても評価指標が変動する可能性がある。

今回は、EuroSATの画像分類タスクを対象に、転移学習を複数回実行し、Seedによる評価指標の変動を確認した。

特に、全体的な評価指標だけでなく、クラスごとのF1-scoreにも着目し、クラスによってばらつきの大きさに違いがあるかを確認した。

## Dataset

- Dataset: [EuroSAT](https://github.com/phelber/EuroSAT)
- Source: torchvision.datasets.EuroSAT
- Number of Classes: 10
- Original Dataset Size: 27,000 images
- Sampling Size: 5,000 images

EuroSATは、衛星画像を10種類の土地利用・土地被覆カテゴリに分類する画像データセットである。

### Class Distribution

| Class | Number of Images |
|---|---:|
| AnnualCrop | 3,000 |
| Forest | 3,000 |
| HerbaceousVegetation | 3,000 |
| Highway | 2,500 |
| Industrial | 2,500 |
| Pasture | 2,000 |
| PermanentCrop | 2,500 |
| Residential | 3,000 |
| River | 2,500 |
| SeaLake | 3,000 |
| **Total** | **27,000** |

元データはクラスごとに2,000～3,000枚で構成されており、比較的均衡したデータセットとなっている。

## What I Tried

- EuroSATを用いた画像分類
- ImageNet事前学習済みResNet50による転移学習
- 畳み込み層の重みを固定した特徴抽出
- 100種類のRandom Seedによる繰り返し学習
- SeedごとのClassification Reportの保存
- クラスごとのF1-scoreの分布比較
- Macro Average F1-scoreの分布確認

## Implementation

### 1. Data Sampling and Split

元データ27,000枚から、計算コストを考慮して5,000枚を層化サンプリングした。

その後、以下の割合で学習・検証・テストデータに分割した。

| Dataset | Ratio | Number of Images |
|---|---:|---:|
| Train | 60% | 3,000 |
| Validation | 20% | 1,000 |
| Test | 20% | 1,000 |
| **Total** | **100%** | **5,000** |

各クラスの割合が大きく変わらないように層化分割を行い、データ分割に使用するSeedは固定した。

### 2. Transfer Learning

ImageNetで事前学習済みのResNet50を特徴抽出器として使用した。

ResNet50の畳み込み層は学習対象から除外し、以下の分類ヘッドを追加した。

1. ResNet50による特徴抽出
2. Global Average Pooling
3. Dropout（0.2）
4. 全結合層（10クラス、Softmax）

モデルの学習条件は以下のとおり。

| Parameter | Value |
|---|---|
| Base Model | ResNet50 |
| Pretrained Weights | ImageNet |
| Input Size | 224 × 224 |
| Batch Size | 32 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss | Categorical Crossentropy |
| Dropout | 0.2 |
| Max Epochs | 100 |
| Early Stopping | Patience = 5 |

Early StoppingではValidation Lossを監視し、改善が見られなくなった場合に学習を終了する設定とした。また、最良の重みに戻してからテストデータの評価を行った。

### 3. Seed Variation

Seedを変更しながら、モデルの構築・学習・評価を繰り返した。

- Seed数：100
- データ分割：固定
- Train / Validation / Test：固定
- モデル構造・学習条件：固定
- 評価データ：固定

各Seedで学習したモデルについて、テストデータのClassification ReportをJSON形式で保存した。

今回の実験では、主にモデルの初期化などに起因する評価指標の変動を確認することを目的とした。

### 4. Evaluation

各SeedのClassification Reportから、以下の指標を抽出した。

- クラスごとのF1-score
- Macro Average F1-score

Macro Average F1-scoreは、各クラスのF1-scoreを単純平均した指標である。

クラスごとの評価指標とMacro Averageの分布を比較することで、全体指標だけでは見えにくいクラス単位の変動も確認した。

## Results

### 1. Macro Average F1-score

100種類のSeedにおけるMacro Average F1-scoreを可視化した。

#### F1-score Across Seeds

![Macro Average F1-score Across Seeds](figs/macro_f1_by_seed.png)

#### F1-score Distribution

![Distribution of Macro Average F1-score](figs/macro_f1_distribution.png)

Macro Average F1-scoreは、おおむね0.92～0.97付近に分布していた。

Seedによって一定の変動は見られたものの、全体指標では比較的まとまった範囲に収まっていた。

### 2. Class-wise F1-score Distribution

各クラスのF1-scoreについて、100種類のSeedによる分布を箱ひげ図で比較した。

![Class-wise F1-score Distribution Across Seeds](figs/classwise_f1_boxplot.png)

クラスによってF1-scoreの分布やばらつきに違いが見られた。

特に、一部のクラスでは最大値と最小値の差が比較的大きく、Seedによって評価指標が変動する傾向が確認できた。

一方で、比較的狭い範囲に分布しているクラスもあり、すべてのクラスで同程度の変動が発生するわけではなかった。

## Discussion

### 1. Macro Averageとクラスごとのばらつき

Macro Average F1-scoreは、クラスごとのF1-scoreを平均した指標である。

そのため、特定のクラスで評価指標が大きく変動していても、他のクラスの変動が小さければ、全体の平均値では変動が目立ちにくくなる可能性がある。

今回の結果でも、Macro Average F1-scoreの分布と比較して、クラス単位では大きなばらつきが見られるケースがあった。

全体指標だけでなく、クラスごとの評価指標も確認することが重要だと考えられる。

### 2. Seedによる評価指標の変動

今回の実験では、データ分割や学習条件を固定していても、Seedによって評価指標に違いが見られた。

特に、一部のクラスではF1-scoreの最大値と最小値に約8ポイント程度の差が見られた。

また、箱ひげ図でもクラスごとに分布の広がりが異なっており、Seedによる変動の大きさはクラスによって異なる傾向が確認できた。

ただし、今回の結果は特定のデータセット・モデル構成・サンプリング条件におけるものであり、一般的に転移学習では同程度の変動が発生するとは限らない。

### 3. 実験条件と再現性

今回の実験では、データ分割を固定したうえでSeedを変更している。

そのため、データの分割方法による違いではなく、主にモデルの初期化や学習時の乱数による影響を確認する構成となっている。

一方、今回は学習後の評価指標を中心に比較しており、Validation Lossの推移やEarly Stoppingが発生したEpoch数などは記録していない。

これらも記録しておけば、評価指標の変動と学習過程の関係を分析できた可能性がある。

## Limitations & Future Work

今回の実験には以下の制約がある。

- 計算コストを考慮し、元データ27,000枚から5,000枚をサンプリングしている。
- データ分割は固定しており、異なるデータ分割による変動は検証していない。
- ResNet50の事前学習済み重みは固定し、追加した分類ヘッドのみを学習している。
- 評価指標はテストデータに対するF1-scoreを中心に確認している。
- Validation Lossの推移やEarly Stoppingが発生したEpoch数は保存していない。
- GPUなどの実行環境による計算上の非決定性について、完全に切り分けた検証は行っていない。

今後の改善案：

- Validation Lossや学習Epoch数をSeedごとに記録する。
- AccuracyやPrecision / Recallなど、他の評価指標も比較する。
- 異なるデータ分割で同様の実験を行う。
- 全データを使用した場合のSeedによる変動を確認する。
- ResNet50以外の事前学習済みモデルでも比較する。
- バックボーンの一部をFine-tuningした場合の変動を確認する。

## Environment

- Python
- TensorFlow / Keras
- PyTorch / torchvision
- scikit-learn
- NumPy / pandas
- Matplotlib

## Summary

EuroSATを用いた画像分類タスクにおいて、ImageNet事前学習済みResNet50による転移学習を100種類のSeedで繰り返し、評価指標の変動を確認した。

Macro Average F1-scoreは比較的まとまった範囲に分布していた一方、クラスごとのF1-scoreには、クラスによって異なるばらつきが見られた。

今回の実験を通じて、全体指標だけでは把握しにくいSeedによる評価指標の変動を、クラス単位でも確認することの重要性を検証した。