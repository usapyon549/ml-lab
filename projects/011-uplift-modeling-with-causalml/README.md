
# uplift modeling with CausalML

Criteo Uplift Datasetを用いて、CausalMLによるUplift Modelingを試した実験。

S-LearnerとX-Learnerを実装し、目的変数の不均衡度合いが異なる `visit` と `conversion` を対象に、推定された介入効果やUplift Curveの違いを比較した。

## Overview

通常の機械学習では、ユーザーが商品を購入するか、サイトを訪問するかといった結果を予測することが多い。

一方、Uplift Modelingでは、施策や介入によってユーザーの行動がどの程度変化するかを推定する。

今回は、Criteoが公開しているUplift Datasetを使用し、CausalMLのMeta-LearnerであるS-LearnerとX-Learnerを試した。

また、目的変数には以下の2種類を使用した。

- `visit`：サイト訪問
- `conversion`：コンバージョン

発生割合の異なる2つの目的変数を用いることで、目的変数の不均衡度合いによる推定結果の違いも確認した。

## Dataset

- Source: [Criteo Uplift Dataset](https://huggingface.co/datasets/criteo/criteo-uplift)
- Features: `f0` ～ `f11`
- Treatment: `treatment`
- Target: `visit` / `conversion`

元データは約1,398万件で、欠損値は確認されなかった。

### Target Distribution

| Target | Positive | Negative | Positive Rate |
|---|---:|---:|---:|
| visit | 656,929 | 13,322,663 | 4.70% |
| conversion | 40,774 | 13,938,818 | 0.29% |

`conversion` は `visit` と比較して、さらに陽性クラスの割合が低い不均衡なデータとなっている。

Treatmentの割合は約85%、Controlは約15%だった。

## What I Tried

- CausalMLによるS-Learner / X-Learnerの実装
- LightGBMをベースモデルとして使用
- `visit` / `conversion` の2種類の目的変数で比較
- Uplift Curveによる累積ゲインの可視化
- CATE（Conditional Average Treatment Effect）の分布確認
- TAU（推定介入効果）に対する特徴量重要度の確認

## Implementation

### 1. Data Sampling

元データは約1,398万件と大規模なため、メモリ使用量を考慮してPolarsを使用した。

`visit` と `conversion` それぞれについて、目的変数のクラスごとにランダムサンプリングを行い、約100万件のデータを抽出した。

その後、`train_test_split` を用いて学習データとテストデータに分割した。

- Train: 70%
- Test: 30%
- Stratify: 各目的変数のクラス比率を維持
- Random State: 42

### 2. S-Learner

S-Learnerでは、Treatmentを特徴量の一つとして扱い、1つのモデルで目的変数を予測する。

今回はCausalMLの `BaseSClassifier` を使用し、ベースモデルにはLightGBMの `LGBMClassifier` を採用した。

### 3. X-Learner

X-Learnerでは、Treatment群とControl群それぞれの結果予測を行い、その差から介入効果を推定する。

今回はCausalMLの `BaseXClassifier` を使用した。

- Outcome Learner: `LGBMClassifier`
- Effect Learner: `LGBMRegressor`

### 4. Evaluation

テストデータに対してCATEを推定し、以下の観点から結果を確認した。

- **Uplift Curve**：推定効果の高いユーザーから順に介入した場合の累積ゲイン
- **CATE Distribution**：ユーザーごとの推定介入効果の分布
- **Feature Importance for TAU**：推定介入効果に対する特徴量重要度

## Results

### 1. Uplift Curve

`visit` と `conversion` それぞれについて、S-LearnerとX-LearnerのUplift Curveを比較した。

#### Target: conversion

![Uplift Curve for conversion](figs/curve_conversion_comparison.png)

#### Target: visit

![Uplift Curve for visit](figs/curve_visit_comparison.png)

今回の結果では、両モデルとも多くの範囲でRandomの基準線を上回る累積ゲインを示した。

`visit` では、S-Learner・X-Learnerともに比較的早い段階でゲインが増加し、その後は増加が緩やかになる傾向が見られた。

`conversion` でも両モデルでゲインの増加が確認できたが、`visit` と比較すると累積ゲインの規模は小さかった。

今回のグラフからは、目的変数やモデルによってUplift Curveの形状が異なることが確認できた。

### 2. Feature Importance for TAU

`conversion` を目的変数とした場合の、S-LearnerとX-Learnerの特徴量重要度を比較した。

![Feature Importance for TAU](figs/feature_importance_conversion_comparison.png)

両モデルで特徴量重要度の順位に違いが見られた。

S-Learnerでは `Feature_002` や `Feature_006` の重要度が高く、X-Learnerでは `Feature_004` や `Feature_011` が上位となった。  
本データでは、プライバシーの観点から元データ復元できないように変換されているため、特徴量の解釈などは今回の実験の対象から外す。

通常の目的変数予測に対する特徴量重要度とは異なり、今回は推定された介入効果（TAU）に対する重要度を確認している。

### 3. CATE Distribution

`conversion` を目的変数とした場合の、S-LearnerとX-LearnerによるCATEの分布を確認した。

![CATE Distribution](figs/cate_distribution_conversion_comparison.png)


両モデルとも、推定されたCATEは0付近に集中していた。

グラフ上のATEは、S-Learnerで約0.001、X-Learnerで約0.002となっていた。

今回の推定では、平均的な介入効果は小さく、ユーザーごとの推定効果にも大きなばらつきは見られなかった。

※ATEの値は、計算処理を修正・再実行した後の結果に更新する。

## Discussion

### 1. Targetによる結果の違い

`visit` と `conversion` では、陽性クラスの割合に大きな差があった。

- `visit`: 約4.70%
- `conversion`: 約0.29%

今回のUplift Curveでは、両方の目的変数でRandomを上回るゲインが確認できた一方、曲線の形状やゲインの規模には違いが見られた。

特に `conversion` は陽性クラスが少なく、介入効果の推定が難しくなる可能性がある。

ただし、今回の結果だけでは、目的変数の不均衡がモデルの性能差を生んだと断定することはできない。

### 2. S-LearnerとX-Learnerの違い

S-LearnerとX-Learnerでは、同じデータ・ベースモデルを使用していても、推定されたCATEや特徴量重要度に違いが見られた。

また、Uplift Curveの形状も完全には一致しなかった。

今回の実験では、どちらか一方が常に優れているという結果にはならず、目的変数や評価対象によって推定結果が異なることを確認できた。

### 3. Uplift Modelingの評価について

Uplift Curveは、推定された介入効果の高いユーザーから順に施策を実施した場合の累積ゲインを確認するための可視化である。

一方、今回の実験ではUplift Curveの形状を中心に比較しており、Qini係数などの定量指標による評価や、複数回の実験による安定性の確認は行っていない。

そのため、今回のグラフだけでモデルの優劣を断定することは避ける。

## Limitations & Future Work

今回の実験には以下の制約がある。

- 計算量を考慮し、元データから約100万件をサンプリングしている。
- S-LearnerとX-LearnerのベースモデルはLightGBMに統一しているが、ハイパーパラメータの最適化は行っていない。
- 傾向スコアの推定・利用は実施していない。
- Uplift Curveの形状による比較が中心で、Qini係数などの定量的な評価は十分に行っていない。
- CATEや特徴量重要度はモデルによる推定結果であり、実際の個人ごとの因果効果を直接観測したものではない。
- 今回の比較だけでは、目的変数の不均衡度合いが推定結果に与える影響を分離して評価できていない。

今後の改善案：

- Qini係数などの定量指標を用いたモデル比較
- 傾向スコアを利用したX-Learnerの検証
- ハイパーパラメータやサンプリング条件を変更した比較
- 複数の乱数シードによる推定結果の安定性確認
- T-LearnerやDR-Learnerなど、他のMeta-Learnerとの比較

## Environment

- Python
- Polars
- pandas / NumPy
- scikit-learn
- LightGBM
- CausalML
- Matplotlib / Seaborn

## Summary

Criteo Uplift Datasetを用いて、CausalMLのS-LearnerとX-Learnerを実装し、`visit` と `conversion` の2種類の目的変数で比較した。

Uplift CurveやCATEの分布、特徴量重要度を確認し、モデルや目的変数によって推定される介入効果に違いが生じることを確認した。

今回の実験を通じて、通常の分類モデルによる行動予測とは異なる、施策による効果の違いを推定するUplift Modelingの基本的な流れを検証した。
