# 研究進度紀錄

**更新日期：2026-11-29**  
**專案：** LASTS 時間序列局部解釋延伸研究  
**資料集：** UCR/UEA ElectricDevices

## 研究問題

在 LASTS 的局部時間序列解釋中，加入子序列位置、距離及成對先後順序，能否讓代理模型更忠實地近似黑箱模型的多類別機率輸出，並讓規則呈現更具時間語意的內容？

研究分成兩個方法變化：

1. 將原始 LASTS 的目標類別對其餘類別的二元分類樹，與預測七類黑箱機率的多輸出回歸樹比較。
2. 固定多輸出回歸樹，消融比較 Binary、位置、距離與順序特徵。

順序特徵用來表達子序列的先後關係，是描述性解釋資訊，不表示因果作用。

## 資料與局部樣本

- 使用 ElectricDevices 官方訓練／測試切分；每個單變量序列長度為 96，共 7 類。
- 一維 CNN 輸出七類預測機率；VAE 與 LASTS latent-neighborhood 流程為測試個案產生局部解碼樣本。
- 消融實驗從官方測試集按真實類別分層抽取 70 個案例，每類 10 個。解釋目標依黑箱預測，而非直接使用真實標籤。
- 每個案例產生 500 個局部時間序列，按目標類別對其餘類別分層切成 350 個 fitting samples 和 150 個 held-out samples。五種表示共用同一案例的樣本及切分。

## 表示方式與代理模型

比較以下五種 shapelet 特徵：

1. **Binary**：子序列是否符合存在門檻。
2. **Binary + Position**：加上最佳匹配起點的正規化位置。
3. **Binary + Distance**：加上最小匹配距離的 fit-set 正規化值。
4. **Binary + Position + Distance**。
5. **Binary + Position + Distance + Order**：每一對子序列以 +1／−1 記錄誰先出現；任一子序列不存在或位置相同時記為 0。

對每個案例，shapelet 模板只用 350 個 fitting samples 學習。shapelet 門檻由 Bayesian 搜尋選定，五個表示再共用相同門檻與模板。每種表示各自訓練一個 `DecisionTreeRegressor`，同時預測七類黑箱機率。

## Bayesian 搜尋範圍與交叉驗證

所有分類樹與回歸樹超參數搜尋都使用 Optuna TPE Bayesian sampler，預設 20 個 trials（前 8 個為 TPE startup trials）；不使用有限網格搜尋。共同樹參數範圍為：

| 參數 | 搜尋範圍 | 型態 |
|---|---:|---|
| `max_depth` | 2–6（含端點） | 整數 |
| `min_samples_split` | 0.01–0.05（含端點） | 連續比例 |
| `min_samples_leaf` | 0.01–0.05（含端點） | 連續比例 |

比例以當次 fitting rows 數量計算。

### LASTS 分類樹及存在門檻

- 搜尋目標：最大化目標類別對其餘類別的分類準確率。
- 門檻分位數候選：`{0.3, 0.5, 0.7}`，與三個樹參數一併由 TPE 搜尋。
- CV：僅用 fitting partition 做 5-fold `StratifiedKFold(shuffle=True)`；每折的門檻分位數以該折 training rows 的 shapelet 距離估計，再用該門檻評分 validation fold。
- shapelet 模板先在完整 fitting partition 學習並固定，因此 CV 的樹分數代表「給定此批 fit-only shapelet 模板」下的門檻與樹參數表現。held-out rows 不會參與模板、門檻或樹參數選擇。
- 選出最佳 trial 後，以完整 fitting partition 重估門檻並重訓分類樹。

### 多輸出回歸樹

- 搜尋目標：最小化七類機率輸出的平均 MAE。
- CV：僅用 fitting partition 做 5-fold `KFold(shuffle=True)`；依五折平均 MAE 選出 trial，再用完整 fitting partition 重訓回歸樹。
- 同一案例中的五種表示使用相同局部樣本、切分、shapelet 模板、存在門檻與樹參數範圍；每個表示各自進行 TPE 搜尋。

所有 CV 隨機切分都由固定 seed 與個案索引決定。150 個 held-out samples 只用於最終計算 fidelity 與分類一致率，不能用來選參數。

## 評估指標

- **主要 fidelity：** held-out 七類機率向量的 MAE。
- **次要 fidelity：** 相同預測上的 MSE；平方誤差對較大的機率差距懲罰更重。
- **分類一致性：** surrogate 與黑箱的 Top-1 類別一致率；LASTS 二元基準另報 target/rest accuracy、F1 和目標類別機率 MAE。
- **複雜度：** 樹深、葉節點數與規則長度，用來觀察忠實度與簡潔度的取捨。
- **配對比較：** 以個案為單位比較表示之間的 MAE／MSE，使用案例層級 bootstrap 信賴區間。

## Bayesian 執行結果

完整消融已完成 70 個案例。下表為 150 個 held-out samples 上的案例平均值；Top-1 為 surrogate 與 CNN 的類別預測一致率，樹複雜度為平均深度與葉節點數。

| Shapelet 表示 | MAE ↓ | MSE ↓ | Top-1 一致率 | 平均深度 | 平均葉數 |
|---|---:|---:|---:|---:|---:|
| Binary | 0.02772 | 0.004591 | 70.0% | 3.63 | 8.90 |
| Binary + Position | 0.02624 | 0.004296 | 72.7% | 4.57 | 14.71 |
| Binary + Distance | 0.02635 | 0.004393 | 72.7% | 4.44 | 14.56 |
| Binary + Position + Distance | 0.02550 | 0.004164 | 74.4% | 4.91 | 16.97 |
| Binary + Position + Distance + Order | **0.02541** | **0.004076** | **74.5%** | 4.89 | 15.96 |

相較 Binary，完整表示的 MAE 平均降低 8.34%（配對 bootstrap 95% CI：−0.003148 至 −0.001567），MSE 降低 11.22%（95% CI：−0.000782 至 −0.000281）；兩個區間均未跨 0。Position + Distance 的 MAE 降低 8.02%（95% CI：−0.003064 至 −0.001470）。

Order 相較 Position + Distance 的平均 MAE 差為 −0.000088（95% CI：−0.000494 至 0.000268），MSE 差為 −0.000088（95% CI：−0.000310 至 0.000094）；區間都跨 0。因此本次結果支持位置與距離特徵在此資料與實驗設計下改善機率忠實度，但尚不足以證明順序特徵能額外降低誤差。順序資訊的價值應另以時間規則案例及規則使用情況評估。完整表示的樹也比 Binary 平均更深、葉節點更多，呈現忠實度與簡潔度的取捨。

單案例原始 LASTS 與回歸樹試跑也已更新為 Bayesian 搜尋；其結果只作為流程可行性示例，不代表跨案例結論。所有最終結果、個案指標、CV 搜尋參數、圖表與執行日誌都收錄在 `results/`。

## 主要參考資料

- Spinnato, F., Guidotti, R., Monreale, A., Nanni, M., Pedreschi, D., & Giannotti, F. (2023). Understanding Any Time Series Classifier with a Subsequence-based Explainer. *ACM Transactions on Knowledge Discovery from Data, 18*(2), 1–34. [DOI](https://doi.org/10.1145/3624480).
- UCR/UEA Time Series Classification Archive. ElectricDevices dataset. [Dataset page](https://www.timeseriesclassification.com/description.php?Dataset=ElectricDevices).

完整 BibTeX 條目見 [`references/references.bib`](../references/references.bib)。
