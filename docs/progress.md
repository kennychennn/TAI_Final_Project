# 研究進度紀錄

**更新日期：2026-11-29**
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

目前預設隨機種子為 17；CNN 最多訓練 25 epochs、VAE 最多 100 epochs，latent dimension 為 8。回歸樹改以 Optuna 的 TPE Bayesian search 調參：每個案例、每種表示預設搜尋 20 組參數，透過五折交叉驗證最小化 MAE；搜尋範圍為 `max_depth ∈ [2, 6]`、`min_samples_split ∈ [0.01, 0.05]`、`min_samples_leaf ∈ [0.01, 0.05]`。原始 LASTS 分類樹仍保留其 GridSearchCV，作為原方法基準。表示消融的配對 bootstrap 以案例為單位重抽 10,000 次；GridSearch 與 TPE 的搜尋策略比較重抽 20,000 次。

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
- 加入逐案例與彙總 MSE、配對 MSE 差異與信賴區間。
- 將資料、程式、第三方原始碼、實驗輸出與文件整理至標準研究目錄。執行方式與檔案說明見 [`README.md`](../README.md)。
- 將回歸樹的超參數搜尋改為 Optuna TPE Bayesian search，包含單案例多輸出回歸樹與五種表示消融程式。
- 以 TPE 重跑完整 70 案例消融，並與舊 GridSearchCV 執行配對比較。兩次執行的案例、局部時間序列、黑箱機率／標籤及 fit／hold-out 切分逐項完全相同。
- 保存 GridSearch 舊結果於 `results/encoding_ablation/gridsearch_prior/`；目前主結果檔是 TPE 執行結果。

## 4. 初步結果

以下是 TPE Bayesian search 執行所得的 70 個案例平均留出誤差；Top-1 為代理樹與黑箱預測類別的一致率。樹深與葉節點數是平均值。

| 子序列表示 | MAE ↓ | MSE ↓ | Top-1 一致率 | 平均深度 | 平均葉數 | MSE 相對 Binary |
|---|---:|---:|---:|---:|---:|---:|
| Binary | 0.027688 | 0.004582 | 70.3% | 3.64 | 8.81 | 基準 |
| Binary + Position | 0.026234 | 0.004306 | 73.0% | 4.54 | 14.60 | −6.02% |
| Binary + Distance | 0.026372 | 0.004401 | 72.5% | 4.41 | 14.59 | −3.95% |
| Binary + Position + Distance | 0.025447 | 0.004160 | **74.5%** | 4.84 | 16.66 | −9.22% |
| Binary + Position + Distance + Order | **0.025253** | **0.004045** | 74.4% | 4.84 | 15.91 | **−11.72%** |

相較 Binary，Binary + Position + Distance + Order 的平均 MAE 降低 8.79%、MSE 降低 11.72%；其 MAE 配對差異為 −0.002435（95% bootstrap 區間：−0.003275 至 −0.001684），MSE 差異為 −0.000537（區間：−0.000802 至 −0.000300）。距離單獨加入的 MSE 差異區間跨 0，改善證據較不明確。

加入順序特徵後，相較 Position + Distance，MAE 平均差異為 −0.000194（95% bootstrap 區間：−0.000596 至 0.000152），MSE 平均差異為 −0.000114（區間：−0.000334 至 0.000064）；兩個區間都跨 0，尚無充分證據說明順序特徵會進一步降低機率誤差。Top-1 一致率也沒有隨加入順序而增加（74.5% 降至 74.4%）。順序特徵仍可作為直接表達先後關係的解釋表示，但此效益需以規則案例分析另行驗證。

### 搜尋策略比較：GridSearchCV vs. TPE Bayesian search

兩次執行沿用完全相同的 70 個案例與留出資料。GridSearchCV 評估 12 組離散參數組合；TPE 搜尋 20 次，參數範圍相近但在範圍內連續取值。下表的差異為 `TPE − GridSearchCV`；誤差差異小於 0 代表 TPE 較好。MAE、MSE 的 95% 案例層級配對 bootstrap 區間在五種表示下都跨 0；Top-1 差異也都很小，未顯示搜尋策略帶來穩定的驗證指標改善。

| 子序列表示 | Δ MAE（95% CI） | Δ MSE（95% CI） | Δ Top-1 |
|---|---:|---:|---:|
| Binary | −0.000046 [−0.000156, 0.000058] | −0.000022 [−0.000056, 0.000009] | −0.13 pp |
| Binary + Position | −0.000120 [−0.000372, 0.000115] | −0.000032 [−0.000112, 0.000049] | +0.34 pp |
| Binary + Distance | +0.000095 [−0.000173, 0.000390] | +0.000010 [−0.000113, 0.000140] | −0.38 pp |
| Binary + Position + Distance | −0.000135 [−0.000349, 0.000066] | −0.000015 [−0.000104, 0.000075] | +0.18 pp |
| Binary + Position + Distance + Order | +0.000161 [−0.000024, 0.000352] | +0.000070 [−0.000006, 0.000156] | −0.31 pp |

GridSearch 執行時間約 671 秒，TPE 約 685 秒。TPE 每臂以 20 次 trial、五折 CV 搜尋，GridSearch 為 12 組參數、五折 CV；因此目前比較的是兩個實用搜尋流程，而非完全相等的候選數或計算預算。結果顯示更換搜尋策略本身沒有明確改變五種編碼的結論；在 TPE 下，完整表示仍有最低平均 MAE／MSE，但加入順序對 Position + Distance 的額外誤差改善不明確。

## 5. 初步解讀

- 在目前 70 個案例中，加入特徵後平均 fidelity 指標較低，完整表示的平均 MAE 與 MSE 最低；TPE 與 GridSearch 的配對指標差異都小，且區間跨 0。
- MSE 相較 MAE 更能反映少數較大的機率誤差；距離單獨加入時，其 MSE 區間跨 0，因此不應宣稱距離必然改善忠實度。
- 順序特徵較核心的預期貢獻，是讓規則明確呈現「高峰先於低谷」等時間先後關係。TPE 下，加入順序後的 MAE／MSE 配對信賴區間跨 0，且 Top-1 未提高；尚不能宣稱順序提升了機率忠實度或整體可理解性。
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
- `results/encoding_ablation/encoding_ablation_result.json`：TPE 逐案例與彙總的 MAE／MSE 結果及配對區間。
- `results/encoding_ablation/encoding_ablation_summary.csv`：摘要表。
- `results/encoding_ablation/gridsearch_prior/`：原 GridSearchCV 結果與資料備份。
- `results/encoding_ablation/search_method_comparison.csv`、`.json`：GridSearchCV 與 TPE 的逐表示配對比較、bootstrap 區間與資料一致性檢查。
- `src/compare_search_results.py`：重現搜尋策略配對比較的程式。
- `results/encoding_ablation/encoding_ablation_mae.png`、`encoding_ablation_mse.svg`：MAE 與 MSE 圖。
- `results/encoding_ablation/encoding_ablation_paired_delta.svg`：MAE 配對差異圖。
- `results/pilot/`：原始 LASTS 與多輸出回歸樹試跑產物。
- `results/logs/`：已完成試跑的日誌。

`encoding_ablation_result.json` 現在是 TPE Bayesian search 的實際結果；舊 GridSearchCV 結果已保留在 `gridsearch_prior/`，不會被重新命名成 Bayesian 結果。搜尋策略比較可用 `python src/compare_search_results.py` 重新產生。
