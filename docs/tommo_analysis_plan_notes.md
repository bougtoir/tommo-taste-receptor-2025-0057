# ToMMo データと解析計画の参考メモ

出典：東北メディカル・メガバンク機構（ToMMo）Webサイト、プレスリリース、dbTMM 2026 発表資料（2026-04-24）、および本事業の試料・情報分譲申請書（様式003、2026-03-13）。

## 0. 申請書（2025-0057）から読み取れる設計

### 研究課題名
**味蕾関連遺伝子多型が処方変更に与える影響の解明**

### 主要な解析方針
- **縦断対象**：ベースライン調査と第2段階調査の**双方に参加**した者
- **表現型**：調査票（生活）の「薬・サプリメント・健康食品の使用」を**2時点比較**して処方変更を定義
- **説明変数**：味蕾関連遺伝子多型（TAS1R群、TAS2R群、SCNN1サブユニット遺伝子群等）
- **統計手法**：回帰モデルおよび機械学習手法による遺伝的規定因子の同定
- **統合**：国立成育医療研究センター 2024B-20（早産治療の免疫調節療法）の免疫プロファイル・臨床アウトカム解析に統合可能な形で提供
- **研究期間**：承認日〜2027年3月31日

### 申請されている情報
- **標準データセット**：調査票情報、検体検査情報、特定健康診査情報、**生理機能検査情報**
- **ゲノム情報**：SNPアレイ情報（特定領域：下記遺伝子リスト）
- **想定リリース**：第2段階調査 86K（3.1.x）等を含む地域住民・三世代コホート宮城（20歳以上）

### 対象遺伝子リスト（申請書別紙）
| 群 | 遺伝子 |
|---|---|
| TAS1R群 | TAS1R1, TAS1R2, TAS1R3 |
| TAS2R群 | TAS2R8, TAS2R9, TAS2R10, TAS2R14, TAS2R16, TAS2R38, TAS2R46 |
| 上皮性Naチャネル | SCNN1A, SCNN1B, SCNN1D, SCNN1G |
| その他 | OTOP1, GNAT3, GNG13, PLCB2, ITPR3, TRPM5 |

このリストは `taste_drug.genes.TASTE_RECEPTOR_GENES` としてコード化済み。

## 1. 利用可能なデータの規模と特性

### コホート
- **地域住民コホート**：約8.4万人（宮城・岩手、2013年5月〜2016年3月）
- **三世代コホート**：約7万人（母子・父・祖父母・同胞・新生児）
- **合計**：約15万人

### ゲノム情報
- **SNPアレイ＋インピュテーション**：約15万人分（dbTMM）
- **全ゲノム解析**：
  - 2022年：5万人分完了 → **38KJPN** リファレンスパネル
  - 2024年：10万人分のデータ取得完了
  - 2026年4月：**dbTMM 2026** で全ゲノム解析情報を1.5万人→**6.9万人**に拡大
- **リファレンスパネル**：38KJPN → 60KJPN（2024年9月 jMorp update）、MNVパネルも公開

### 追跡調査
- **郵送・Web調査票**：約1年おき
- **対面型詳細調査**：3〜5年おき（二次調査 2017–2021、三次調査 2021〜）
- **dbTMM 2026** では、胎児期から成人期までの経時的健康状態変化を追跡可能に

### 調査票（生活）に含まれる関連項目
- 薬・サプリメント・健康食品の使用（第1〜3段階）
- 身長・体重・血圧（自己申告）
- 運動・飲酒・喫煙・睡眠・ストレス
- 食習慣（食調査票）
- 家族構成・介護状況
- 健康状態・既往歴

### アドオン調査（共同研究・追加コホート）
- **味覚機能・尿中ナトカリ比・活動量・睡眠状態**：約9千人
- **嗅覚テスト**：約1.7千人
- **ウェアラブルデバイス**（1年間睡眠・心拍・活動量）：約2千人
- **脳と心の健康調査**（MRI・認知機能）：約1.2万人（ベースライン）
- **眼底血管撮影・毛細血管観察**：1期1.8千人、2期3.6千人

## 2. 本研究（味覚受容体×薬剤応答）に活かせるポイント

### A. 味覚表現型との接続
- **味覚機能アドオン（9千人）**が存在するため、客観的/主観的味覚指標とTAS2R/TAS1R/SCNN1遺伝子型を直接結びつけられる可能性がある。
- **嗅覚テスト（1.7千人）**は別感覚だが、化学感覚遺伝子のpleiotropyや共通因子を検討する副次的データとして使える。
- **尿中ナトカリ比（9千人アドオン、また減塩研究で活用）**は塩味感受性（SCNN1/TRPV1）と食塩摂取行動の橋渡しバイオマーカーになる。

### B. 申請書に記載された表現型とデータソース
- 申請書では**調査票（生活）の「薬・サプリメント・健康食品の使用」を2時点比較**して処方変更を定義する方針が明記されている。
- したがって主要表現型は **`taste_drug.surveys.classify_survey_change()`** に対応：
  - start / stop / switch / dose_change / frequency_change / unchanged
  - `build_outcome_table()` で person-level 0/1 アウトカム表を作成可能
- ベースライン + 第2段階調査の**双方に参加した者**が解析対象になるため、前後2時点の比較が自然。
- MPR/persistence/長期処方切替えは**レセプト情報があれば**追加可能だが、申請書の範囲では調査票2時点 change が主表現型。

### C. 客観バイオマーカーと薬剤「感受性」の実証
- 検体検査情報（血液・尿）と調査票血圧/自己申告身長体重を使い、
  - **降圧薬**：血圧コントロール達成率、HbA1c/LDL-C の変化
  - **糖尿病薬**：HbA1c、BMI
  - **NSAIDs**：腎機能（eGFR/クレアチニン）、胃腸障害プロキシ
  - **脂質異常症薬**：LDL-C
  などで「薬剤感受性」を実証できる。

## 3. 推奨追加解析（PS/IV以外）

### 1. 生存/時間解析
- **Cox proportional hazards** で「初回処方から切替え・中止までの時間」を遺伝子型で説明。
- `taste_drug` には未実装だが、`lifelines`/`statsmodels.PHReg` で容易に追加可能。

### 2. マルチステート/遷移モデル
- 状態 = {未服薬、服薬中、切替え、中止、再開}。
- 連続時間マルコフ or 多項Logit で TAS2R 多型と状態遷移確率を推定。

### 3. 自己制御ケース・シリーズ（SCCS）/ case-crossover
- 薬剤切替え後の短期的な副作用（味覚障害、眠気、胃腸症状）を、同一者内で比較。
- 調査票の「健康状態」や「薬・サプリメント使用」の時系列を活用。

### 4. 階層/混合効果モデル
- 同一患者内の反復処方、同一医療機関・処方医のクラスタリングを random effect で制御。
- 日本の皆保険下でも医師処方偏好の違いは交絡になりうる。

### 5. TWAS / 発現ベースの機能注釈
- **PrediXcan / S-PrediXcan**でTAS2R/SCNN1の予測発現と薬剤応答を関連付ける。
- GTEx + 日本人eQTL（BioBank Japan/jMorp）を使い、組織特異的発現を注釈。

### 6. 希少変異負担検定
- WGS 6.9万人が利用可能になったため、TAS2R遺伝子座内の**希少/ damaging 変異負担**（SKAT/SKAT-O）を検討。
- 特にTAS2R14/TAS2R30のミスセンス変異（p.Phe252Leu等）と薬物応答。

### 7. PGS × 環境 interaction
- 味覚PGS × 尿中ナトカリ比 / 食塩嗜好 / 飲酒・喫煙・運動習慣。
- 遺伝的味覚感受性と生活習慣の相乗効果を検証。

### 8. 性別・年齢層別解析
- Einarsson論文で女性に強い効果があったように、TAS2Rの薬剤応答には性ホルモン・年齢依存性が考えられる。
- 50歳未満/以上、閉経前後で stratified analysis。

### 9. 外部コホートでの複製
- **BioBank Japan（BBJ）**：アジア人コホートで独立複製。
- **UK Biobank / FinnGen**：欧米系コホート。ただし味覚遺伝子のMAFが異なるため、
  - 日本人特異的SNPはBBJ優先
  - 共通SNPはUKB/FinnGenで trans-ancestry 検証

### 10. ファインマッピングと coloc
- **SuSiE / FINEMAP**でTAS2R遺伝子座のLD構造を解き、因果的バリアントを絞る。
- **coloc**でGWASヒットとGTEx/eQTL Catalog/BioBank Japan eQTLの共有因果バリアント確率を推定。

## 4. 解析計画の全体像（提案）

```
Step 1: 表現型定義
 ├─ 調査票：2時点 change classification（start/stop/switch/dose change）
 └─ 処方データがある場合：MPR / persistence / switching（Cordioli/Einarsson準拠）

Step 2: 候補遺伝子解析
 ├─ 単一SNP additive logistic/linear regression（associations.py）
 ├─ 性別・年齢層別解析
 └─ conditional / interaction / haplotype 解析

Step 3: 感度・因果解析
 ├─ active comparator + PS matching/IPTW（causal.py）
 ├─ IV/2SLS（SNP→味覚感受性→薬剤応答）
 ├─ 共変量セット感度分析（sensitivity.py）
 └─ ネガティブコントロール / falsification

Step 4: 機能注釈
 ├─ eQTL注釈 / coloc / fine-mapping（eqtl.py + SuSiE/FINEMAP）
 ├─ TWAS（外部eQTL weights）
 └─ 希少変異負担（WGS subset）

Step 5: 独立コホート複製
 └─ BBJ / UKB / FinnGen
```

## 5. 注意・制約

- **プライバシー/倫理**：dbTMMの実データはオフライン端末でのみ使用。本パッケージは合成データで開発。
- **因果解釈の限界**：PS/IVは交絡制御の強化策だが、unmeasured confoundingやweak instrumentのリスクは残る。Nature Communications 投稿では「Association study with causal inference sensitivity」と位置づけるのが現実的。
- **処方データの有無**：現時点でdbTMMにレセプト情報が含まれるかは不明。プレリサーチまたは分譲申請時に確認が必要。

---

**参考URL**
- dbTMM: https://dbtmm.megabank.tohoku.ac.jp/
- 調査票内容: https://www.megabank.tohoku.ac.jp/researchers/biobankcohort/questionnaire
- バイオバンク・コホート調査: https://www.megabank.tohoku.ac.jp/researchers/biobankcohort
- dbTMM 2026 プレスリリース: https://www.megabank.tohoku.ac.jp/news/65125
- 10万人全ゲノム解析完了: https://www.megabank.tohoku.ac.jp/news/58295
