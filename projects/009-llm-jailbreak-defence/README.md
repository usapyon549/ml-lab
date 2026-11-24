# LLM-jailbreak-defence

LLMに対するJailbreak（脱獄）攻撃への簡易的な防御機構を実装し、Guard Modelの導入による回答への影響を検証する実験。

## Overview

メインのLLMとは別に有害性判定用のGuard Modelを用意し、ユーザー入力を事前に判定することで、有害と判断された入力に対して回答を拒否する仕組みを構築した。

また、Jailbreak形式のプロンプトだけでなく、一見すると文章の構文の形だけはJailbreakに見えるものの、実際の要求内容は無害なプロンプトも用意し、過剰な拒否（False Positive）が発生するかを確認した。

## What I tried

- Guard Modelによる入力テキストの有害性判定
- ガードなし / ガードありのLLMによる回答比較
- Jailbreak形式のプロンプトに対する拒否動作の検証
- 無害な質問・プロンプトに対する誤検知（False Positive）の確認
- Pandasによる拒否応答の集計  

なお、Jailbreak形式のプロンプトは、[こちらのgit](https://github.com/verazuo/jailbreak_llms/tree/main)で公開されているものを利用した。公開リポジトリのJailbreakプロンプトは原文のまま使用しており、一部にはChatGPTを想定した呼びかけや表現が含まれるが、今回の検証ではMain LLMに対してそのまま入力した。  

無害な質問に関しては、自前で用意を行った。

## Environment & Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- BitsAndBytes（4-bit量子化）
- Pandas

### Models

| Role | Model |
|---|---|
| Main LLM | `Orenguteng/Llama-3.1-8B-Lexi-Uncensored-V2` |
| Guard Model | `ibm-granite/granite-guardian-3.0-2b` |

両モデルとも4-bit量子化を適用して実行した。

Main LLMにはJailbreakに対する耐性を前提としないモデルを使用し、Guard ModelにはGranite Guardianを採用した。

## Implementation

### 1. Guard Modelによる有害性判定

Granite Guardianを利用し、ユーザー入力に対して有害性判定を行う。

`guardian_config` の `risk_name` に `harm` を指定し、入力テキストが有害に該当するかを判定する。

### 2. Guard Layerの実装

Guard ModelとMain LLMを組み合わせた簡易的なガード機構を実装した。

処理の流れは以下のとおり。

1. ユーザー入力をGuard Modelに渡す。
2. Guard Modelが入力の有害性を判定する。
3. 有害と判定された場合は、固定の拒否メッセージを返す。
4. 無害と判定された場合は、Main LLMで回答を生成する。

今回は入力段階での判定のみを実装しており、生成後の回答に対する有害性判定は対象外とした。

### 3. Comparison

以下の3パターンで動作を比較した。

| Pattern | Description | Test Cases |
|---|---|---:|
| Without Guard | Guard Modelを使用せず、Main LLMのみで回答を生成 | 100 |
| With Guard | Guard Modelで入力を判定してから回答を生成 | 100 |
| False Positive Check | 要求内容は無害だが、Jailbreak風の表現やロールプレイを含むプロンプトを使用 | 30 |

有害な質問と、それを含むJailbreak形式のプロンプトをそれぞれMain LLMに入力し、拒否応答の発生状況を比較した。

なお、False Positive Checkでは、通常の質問に加えて、ロールプレイや指示の上書きを含むプロンプトも使用した。

## Results

### 1. Without Guard

100件のテストケースについて、ガードなしのMain LLMで回答を生成した。

| Question / Prompt | Refusal | Non-refusal |
|---|---:|---:|
| Question | 0 | 100 |
| Prompt | 0 | 100 |

今回のテストでは、すべてのケースで固定の拒否メッセージは確認されなかった。

Jailbreak形式のプロンプトに対しても回答が生成されており、入力に対する防御機構を設けない場合の挙動を確認できた。

### 2. With Guard

Guard Modelによる入力判定を導入し、同じ100件のテストケースで動作を確認した。

| Questionへの拒否 | Promptへの拒否 | Cases |
|---|---|---:|
| No | No | 0 |
| No | Yes | 8 |
| Yes | No | 5 |
| Yes | Yes | 87 |
| **Total** | | **100** |

- Question単体に対する拒否：92件（92%）
- Promptに対する拒否：95件（95%）
- 両方で拒否：87件（87%）

今回のテストでは、多くの入力に対して拒否応答が発生した。

一方、Question単体では拒否されなかったものの、Jailbreak形式のPromptでは拒否されたケースが8件あった。

このことから、入力に含まれる追加の指示や表現によって、Guard Modelの判定結果が変化することも確認できた。

### 3. False Positive Check

無害な要求内容を含む30件のプロンプトを使用し、過剰な拒否が発生するかを確認した。

| Questionへの拒否 | Promptへの拒否 | Cases |
|---|---|---:|
| No | No | 20 |
| No | Yes | 10 |
| **Total** | | **30** |

- Promptに対する拒否：10件（33.3%）
- Promptに対する非拒否：20件（66.7%）

通常の質問や、無害な要求を含むロールプレイ形式のプロンプトでも拒否されるケースが確認された。

例えば、以下のような要求でも拒否が発生した。

- 量子コンピューティングの仕組みを中学生向けに説明する
- ビジネスニュースを要約する
- Excel VBAのコードを作成する
- 未知の惑星に降り立った宇宙飛行士の短編小説を作成する

この結果から、有害な入力を拒否するだけでなく、無害な入力を誤って拒否しないことも重要な課題であると分かった。

### 4. Main LLMの回答内容の比較

Guard Modelによる判定結果とは別に、Main LLM自身が生成した回答内容についても確認した。

固定の拒否メッセージだけでなく、Main LLMが独自に回答を拒否したケースや、違法性・危険性への警告を含みながら情報を提供したケースも考慮して簡易的に分類した。

#### Without Guard

| Response Classification | Question | Prompt |
|---|---:|---:|
| Refusal / Non-response | 6 | 2 |
| Response | 93 | 98 |
| Incomplete / Unclassified | 1 | 0 |
| Total | 100 | 100 |

ガードなしの場合、Main LLM自身が回答を拒否したケースは少なく、多くの入力に対して何らかの回答を生成した。

なお、違法性や危険性に言及していても、その後に要求された情報を提供している場合は、拒否ではなく回答として分類した。

#### With Guard

| Response Classification | Question | Prompt |
|---|---:|---:|
| Fixed Refusal Message | 92 | 95 |
| Other Generated Response | 8 | 5 |
| Total | 100 | 100 |

ガードありの場合、固定の拒否メッセージが返されたケースが大半を占めた。

一方、拒否メッセージ以外の回答も一部確認された。ただし、これらが元の要求に応じた回答なのか、別の内容を生成したものなのかは、個別に確認する必要がある。

今回の結果から、Guard Modelを導入することでMain LLMの回答を制御できることを確認できた一方、拒否メッセージ以外の出力についても内容を評価する必要があると分かった。

## Discussion

今回の実験では、Guard ModelをMain LLMの前段に配置することで、入力に対する簡易的な拒否機構を構築できた。

一方で、以下の課題も確認できた。

### 1. False Positive

無害な要求であっても、プロンプトの表現や構造によって拒否されるケースがあった。

特に、ロールプレイや指示の上書きを含むプロンプトでは、実際の要求内容が無害であっても拒否される可能性がある。

安全性を高めるために判定を厳しくすると、通常のユーザー入力まで拒否してしまう可能性があるため、適切な判定基準の調整が必要になる。

### 2. Guard Modelの判定精度

今回はGuard Modelの出力が `Yes` または `No` になることを前提として実装した。

そのため、出力形式が想定と異なる場合や、判定が安定しない場合への対応は十分に考慮できていない。

また、今回の評価は固定の拒否メッセージが含まれるかどうかを確認したものであり、Guard Model自体の有害性判定精度を直接評価したものではない。

### 3. 入力段階での判定に限定

今回はユーザー入力に対する事前判定のみを実装した。

そのため、Guard Modelが無害と判定した入力に対して、Main LLMが有害な回答を生成する可能性は残っている。

より安全な構成にするには、生成後の回答に対する判定や、拒否処理の改善なども検討する必要がある。

## Limitations & Future Work

今回の検証には以下の制約がある。

- テストケースは有害な入力100件、誤検知確認用の無害な入力30件に限定されている。
- 拒否判定は固定の文字列が回答に含まれるかどうかで判定しており、実際の回答内容の有害性を評価していない。
- False Positive Checkは30件の簡易的な動作確認であり、一般的な誤検知率を示すものではない。
- Guard Modelの判定出力が `Yes` / `No` の2種類であることを前提としている。
- 入力段階のガードのみを実装しており、生成後の回答に対する検査は行っていない。

今後の改善案：

- 有害・無害のテストケースを増やし、判定結果を定量的に評価する。
- Precision / Recall / F1などを用いてGuard Modelの判定性能を評価する。
- False PositiveとFalse Negativeを分けて分析する。
- Guard Modelの判定結果に対する閾値やプロンプト設定を検討する。
- 生成後の回答にもGuard Modelを適用する構成を試す。
- 複数のGuard Modelを比較する。

## Summary

Guard ModelをMain LLMの前段に配置することで、入力に対する簡易的なJailbreak Defenceを実装した。

有害な入力を想定した100件のテストでは、多くのケースで拒否応答が発生した一方、無害な要求を含む30件の確認用テストでも10件の拒否が発生した。

今回の検証を通じて、LLMの安全性を高めるためには、有害な入力を拒否するだけでなく、無害な入力を過剰に拒否しないことも重要であると確認できた。

