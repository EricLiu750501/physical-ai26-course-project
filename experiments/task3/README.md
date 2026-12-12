# Task 3 積木收集實驗

截至 2026-12-12，本組已完成兩組各 100 回合的資料收集與 ACT 訓練。第一輪改善模型在 12 月 11 日 00:22（台北時間）完成 100k 步，評估排程已暫停。每個評估回合限時 60 秒，三塊積木須同時在盒內才算成功。

| 資料與推論設定 | 收集位置場景 | 課程公開場景 |
| --- | ---: | ---: |
| 原始 100 筆，ACT 20k，每次執行 25 步 | 0/20 | 0/20 |
| 原始 100 筆，ACT 100k，每次執行 25 步 | 2/20，診斷重測 1/20 | 0/20 |
| 原始 100 筆，ACT 100k，逐步重新預測並加權平均（TE） | **24/50** | **0/50** |
| 改善 100 筆，ACT 100k | 待評估 | 待評估 |

收集位置場景沿用示範時的積木位置範圍與公開評測的光線範圍。50 回合對照使用 seed 2417、4 個並行環境及相同權重。三塊積木的位置在收集位置場景全部受資料覆蓋，同時符合位置與光線覆蓋的有 16 回合，其中成功 6 回合。公開場景的綠、紅位置各有 0/50 落在已覆蓋格，藍色為 8/50。

### 模型實際看到的畫面

| 成功搬運最後一塊紅積木 | 紅積木抓空 | 公開場景第 56 秒 |
| --- | --- | --- |
| ![綠藍已入盒，手臂帶著紅塊前往盒子](results/baseline/success-carry-red.png) | ![綠藍已入盒，夾爪落在紅塊旁邊](results/baseline/miss-red.png) | ![公開場景接近時限，盒內仍無積木](results/baseline/public-stalled.png) |

三張圖分別來自收集位置 episode 3 第 36 秒、收集位置 episode 0 第 48 秒、公開場景 episode 0 第 56 秒。第一個回合最後成功。公開場景 50 回合均未出現夾爪閉合，停滯時間中位數為 48.5 秒。

### 組員可以直接使用的材料

- 整理失敗模式與重試成功數：[逐回合分析](results/baseline/failure_analysis.txt)、[收集位置紀錄](results/baseline/id_te/episodes.jsonl)、[公開場景紀錄](results/baseline/public_te/episodes.jsonl)。
- 設計下一批場景：[覆蓋規格](../../my_specs)、[公開場景的資料缺口](results/baseline/public_te/coverage.txt)、[改善資料集的覆蓋圖](results/robust100/coverage)。
- 準備報告與海報：[英文草稿](../../docs/report/report_draft.md)、[原始模型訓練曲線](results/baseline/loss.png)、[模型與資料統計](results/summary.json)、[實驗交接](../../docs/task3-act-handoff.md)。

### 重現實驗

[workstation](workstation) 保存本機實驗使用的 Windows 與 WSL 腳本，目錄結構對應原工作站的 `D:/IsaacSim/Task3`。環境配置、課程依賴版本與歷次指令見[交接文件](../../docs/task3-act-handoff.md)。移至另一台主機時，需要依腳本設定配置或調整 Windows 磁碟與 WSL 專案路徑。

1. **環境。** 模擬端使用 Windows 原生 Isaac Sim 5.1.0。工作站根目錄下的 `course/` 為含相機修正的課程 checkout，旁邊是 `dependencies/IsaacLab`、`dependencies/LeIsaac`、Windows Python 依賴與預訓練模型快取。WSL checkout 使用自己的 `.venv`，並透過 `/mnt/d/IsaacSim/Task3` 讀取資料。課程安裝步驟見[環境文件](../../docs/getting_started.md)。
2. **收集與驗證。** [原始收集](workstation/collection100)與[改善收集](workstation/collection_robust)使用官方 LeRobot recorder。兩組各保留 100 筆，原始為 242,500 幀，改善為 276,622 幀，其中 48 筆含抓取重試。原始批次來源與 seed 紀錄見[原始 manifest](results/baseline/collection-manifest.json)與[改善 manifest](results/robust100/collection-manifest.json)。改善資料首批使用收集器 v4，其餘使用 v5；收錄的程式是之後的 v6，增加以盒子當下位姿驗證的步驟。原歷史資料缺少盒子位姿，無法從資料數值逐筆重建這個檢查。
3. **訓練與評估。** WSL 的 [train.sh](workstation/pipeline/train.sh) 從有 `.venv` 的專案根目錄執行，參數為 run 名稱、資料集名稱、步數。兩組訓練使用 seed 1000、batch 12、chunk 50、100k 步。Windows 的 [run.ps1](workstation/pipeline/run.ps1) 負責檢查現有 checkpoint、建立 TE 設定並逐場景評估。[本機位置設定](workstation/evaluation/task3_local_id_eval.py)與[課程公開設定](../../eval/toy_blocks_collection_eval.py)對應上表兩欄。
4. **核對結果。** [summary.json](results/summary.json) 記錄模型權重的 SHA-256，可用來比對各自的 checkpoint。公開下載資料集和模型權重的 Hugging Face 連結仍待補。正式的兩組前後比較，還缺改善模型在相同設定下的兩組 50 回合 rollout。

第二輪規劃為擴大起始位置與光線範圍，增加 200 筆示範，再與第一輪 100 筆合併。截至本次整理，只有小批試收。
