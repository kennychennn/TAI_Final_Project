# 研究進度紀錄

**更新日期：2026-11-28**  
**專案：** LASTS 時間序列局部解釋延伸研究  
**資料集：** UCR/UEA ElectricDevices

## 1. 研究問題與動機

研究探討：在 LASTS 的局部時間序列解釋中，加入子序列的位置、距離與成對先後順序資訊，能否改善代理模型對黑箱多類別機率輸出的忠實度，並產生更具時間語意的規則。

原始 LASTS 以子序列是否出現的二元特徵建立局部分類樹，解釋目標類別相對於其他類別的決策。這種表示無法直接區分相同子序列組合在不同位置或不同先後次序下的樣本，也沒有完整呈現所有類別的預測機率。本專案因此分開研究兩項變化：以多輸出回歸樹近似七類機率，以及在固定回歸樹架構下比較不同子序列表示。

## 2. 方法與實驗設計

### 黑箱與局部樣本

- 資料採用 ElectricDevices 官方訓練／測試切分；序列長度為 96，類別數為 7。
- 黑箱分類器為一維 CNN，輸出七類預測機率。
- 使用 VAE 與 LASTS 的 latent-neighborhood 流程產生局部解碼時間序列。
- 消融實驗從測試集按真實類別分層抽取 70 個案例，每類 10 個。若黑箱對案例分類錯誤，解釋目標仍是黑箱預測類別；VAE 重建需維持該黑箱預測類別。
- 每個案例產生 500 個局部樣本：350 個用於擬合，150 個留出評估。五種表示共用同一組局部樣本及切分。

### 代理模型與表示方式

消融實驗固定使用多輸出 `DecisionTreeRegressor` 預測七類黑箱機率，使用相同的交叉驗證與樹參數搜尋流程。每個案例共用同一批 fit-only shapelet 模板、存在門檻與距離尺度；距離尺度以 fitting samples 的第 95 百分位數估計。

目前預設隨機種子為 17；CNN 最多訓練 25 epochs、VAE 最多 100 epochs，latent dimension 為 8。回歸樹改以 Optuna 的 TPE Bayesian search 調參：每個案例、每種表示預設搜尋 20 組參數，透過五折交叉驗證最小化 MAE；搜尋範圍為 `max_depth ∈ [2, 6]`、`min_samples_split ∈ [0.01, 0.05]`、`min_samples_leaf ∈ [0.01, 0.05]`。原始 LASTS 分類樹仍保留其 GridSearchCV，作為原方法基準。配對 bootstrap 以案例為單位重抽 10,000 次。

比較五種表示：

1. **Binary**：子序列是否達到存在門檻。
2. **Binary + Position**：加入最佳匹配起點的正規化位置。
3. **Binary + Distance**：加入正規化的最小匹配距離。
4. **Binary + Position + Distance**。
5. **Binary + Position + Distance + Order**：對 8 個子序列形成 28 個配對特徵；若兩者皆出現，以 +1／−1 表示哪個先出現，否則為 0。

順序特徵的主要方法價值，是將「哪個子序列先出現」直接寫成代理樹可使用的特徵，讓規則能表達時間先後關係。它是局部描述性關係，不是因果證據。當位置特徵已同時存在時，先後次序原則上可由兩個位置推得；成對順序特徵的研究重點，是檢驗顯式編碼能否讓代理樹更容易近似及表達這種關係。

### 評估指標

- **主要指標：** 留出樣本上，代理模型與黑箱七類機率向量的 MAE。
- **補充指標：** 相同預測上的 MSE；平方誤差會更強烈懲罰較大的機率差距。
- **其他結果：** Top-1 類別一致率、目標類別機率 MAE、樹深與葉節點數。
- **配對比較：** 以 70 個案例為單位比較各表示的 MAE／MSE 差異，並以案例層級 bootstrap 計算 95% 區間。
- 樹的超參數搜尋仍以五折交叉驗證 MAE 為準，因此 MSE 是相同模型預測的次要評估指標，並非另以 MSE 調參的模型。

## 3. 目前完成項目

- 完成原始 LASTS 的單案例可行性試跑。
- 完成固定 Binary 特徵、改用七輸出回歸樹的原型。
- 完成 70 個案例、五種表示的消融實驗。
- 加入逐案例與彙總 MSE、配對 MSE 差異與信賴區間；目前已保存的逐案例 RMSE 可平方還原 MSE，更新後的程式會在新執行時直接計算 MSE。
- 將資料、程式、第三方原始碼、實驗輸出與文件整理至標準研究目錄。執行方式與檔案說明見 [`README.md`](../README.md)。
- 將回歸樹的超參數搜尋改為 Optuna TPE Bayesian search，包含單案例多輸出回歸樹與五種表示消融程式；已保存的結果尚未以新搜尋流程重跑。

## 4. 初步結果

以下 MAE／MSE 為先前 GridSearchCV 執行所得的 70 個案例平均留出誤差，**不是 Bayesian search 的結果**；Top-1 為代理樹與黑箱預測類別的一致率。樹深與葉節點數是平均值。程式已更新為 TPE 搜尋；須重新執行消融後，才能報告新搜尋結果。

| 子序列表示 | MAE ↓ | MSE ↓ | Top-1 一致率 | 平均深度 | 平均葉數 | MSE 相對 Binary |
|---|---:|---:|---:|---:|---:|---:|
| Binary | 0.027734 | 0.004604 | 70.4% | 3.56 | 9.03 | 基準 |
| Binary + Position | 0.026354 | 0.004338 | 72.7% | 4.51 | 14.99 | −5.78% |
| Binary + Distance | 0.026277 | 0.004392 | 72.9% | 4.53 | 14.27 | −4.62% |
| Binary + Position + Distance | 0.025582 | 0.004174 | 74.4% | 4.84 | 16.30 | −9.33% |
| Binary + Position + Distance + Order | **0.025092** | **0.003976** | **74.7%** | 4.89 | 15.86 | **−13.65%** |

相較 Binary，加入位置、距離、順序的完整表示，在本次樣本的平均 MAE 降低約 9.53%，平均 MSE 降低約 13.65%。MSE 的配對 bootstrap 區間顯示：Binary + Position、Binary + Position + Distance，以及完整表示的平均差異區間未跨 0；Binary + Distance 的區間跨 0，單獨距離特徵的改善證據較不明確。

加入順序特徵後，相較 Position + Distance，平均 MAE 差異為 −0.000490（95% bootstrap 區間：−0.000900 至 −0.000123），平均 MSE 差異為 −0.000199（區間：−0.000388 至 −0.000046）。但 MAE 僅 31/70 個案例改善，MSE 僅 29/70 個案例改善，顯示整體平均降低並不代表個別案例普遍受益。

## 5. 初步解讀

- 在目前 70 個案例中，加入特徵後平均 fidelity 指標較低，完整表示的平均 MAE 與 MSE 最低。
- MSE 相較 MAE 更能反映少數較大的機率誤差；距離單獨加入時，其 MSE 區間跨 0，因此不應宣稱距離必然改善忠實度。
- 順序特徵較核心的預期貢獻，是讓規則明確呈現「高峰先於低谷」等時間先後關係。僅憑目前 MAE／MSE 結果，還不能證明規則的可理解性已改善。
- 完整表示的平均樹深與 Binary 基準相比增加，表示 fidelity 與解釋簡潔度可能存在取捨。

## 6. 限制與下一步

### 限制

1. 目前消融只涵蓋一個資料集及 70 個測試案例，不能代表完整的 7,711 筆測試資料。
2. 局部解釋結果依賴 CNN、VAE、latent sampling、shapelet 選取與門檻設定。
3. 目前以 MAE／MSE、Top-1 與樹複雜度評估；尚未直接量化規則能否區分相同子序列、相反順序的案例。
4. Order 特徵是先後關係表示，不代表子序列之間或對分類結果具有因果作用。
5. 多輸出回歸樹是 LIMETREE-inspired 原型，不等同於重現 LIMETREE 原論文實作。
6. 新版回歸樹使用 TPE Bayesian search；原始 LASTS 分類樹保留 GridSearchCV。兩者搜尋範圍相近，但搜尋演算法與 CV 目標不同，單案例差異不能單獨歸因於樹類型。

### 建議後續工作

1. 製作配對案例：選出子序列存在狀態相同、但順序相反的樣本，並比較黑箱機率、代理預測及規則敘述。
2. 量化順序規則的使用率、覆蓋樣本數、規則長度及命中率，檢驗解釋表達是否更具體。
3. 增加隨機種子或測試案例數，確認 MAE／MSE 的趨勢是否穩定。
4. 在展示結果時分開呈現 fidelity 指標與解釋性案例，避免把誤差改善直接等同於可解釋性改善。

## 7. 主要參考資料

- Spinnato, F., Guidotti, R., Monreale, A., Nanni, M., Pedreschi, D., & Giannotti, F. (2023). Understanding Any Time Series Classifier with a Subsequence-based Explainer. *ACM Transactions on Knowledge Discovery from Data, 18*(2), 1–34. [https://doi.org/10.1145/3624480](https://doi.org/10.1145/3624480).
- UCR/UEA Time Series Classification Archive. ElectricDevices dataset. [Dataset page](https://www.timeseriesclassification.com/description.php?Dataset=ElectricDevices).
- LASTS source code: [github.com/fspinna/lasts](https://github.com/fspinna/lasts), pinned at commit `95cef75c6908f6942c7d870e5093c256eac660f6` with the local patch documented under `third_party/`.

Complete BibTeX entries are in [`references/references.bib`](../references/references.bib).

## 8. 主要產物

- `src/`：原始 LASTS、七輸出回歸樹及五臂消融程式。
- `results/encoding_ablation/encoding_ablation_result.json`：逐案例與彙總的 MAE／MSE 結果及配對區間。
- `results/encoding_ablation/encoding_ablation_summary.csv`：摘要表。
- `results/encoding_ablation/encoding_ablation_mae.png`、`encoding_ablation_mse.svg`：MAE 與 MSE 圖。
- `results/encoding_ablation/encoding_ablation_paired_delta.svg`：MAE 配對差異圖。
- `results/pilot/`：原始 LASTS 與多輸出回歸樹試跑產物。
- `results/logs/`：已完成試跑的日誌。
