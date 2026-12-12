# Task 3 ACT 進度與驗證交接

截至 2026-12-12，第一輪改善模型已在 12 月 11 日 00:22 完成 100k 步訓練，排程暫停，rollout 待測。第二輪尚未正式收集。成績、原始紀錄及程式見[小組實驗入口](../experiments/task3/README.md)。

以下保留 2026-12-10 的實驗紀錄，時區為 Asia/Taipei。這份交接供 Claude 在同一台 Windows 與 WSL2 主機上接手 Task 3。當前目標是重現 ACT 在三塊積木入盒任務的表現，確認縮短動作執行長度是否改善，以及光線或手臂阻尼能否解釋部分失敗。背景工作持續更新下列狀態檔。

## 任務與本機環境

- Task 3 Toy Blocks Collection 使用 Franka Panda，把綠色橋形、藍色圓柱與紅色三角積木放進收納盒。課程 rollout 以同一回合三塊都進盒作為成功，時限為 60 個模擬秒。
- WSL Ubuntu-26.04 的工作目錄是 `/home/user/physical_final/physical-ai26-course-project`。用 repo 的 `.venv` 執行 LeRobot 0.4.4、訓練、資料驗證及報告。PyTorch 為 2.7.0+cu128，GPU 為 RTX 5070 Ti 16 GB。已用 PyAV 讀回影片。
- Windows 原生 Isaac Sim 5.1.0 位於 `D:/IsaacSim/5.1.0`。本機啟動器及實驗位於 `D:/IsaacSim/Task3`，對應 WSL 路徑 `/mnt/d/IsaacSim/Task3`。模擬用 Windows D3D12，訓練在 WSL 使用同一份本機資料。課程配套是 Isaac Lab `4df6560e187f2cc66685b41b21b259f4485d0c22` 與 LeIsaac `24d3bcd3f1e4585740fc79921782c41617237812`。
- 本機 Git `main` 已快轉到課程相機修正 `99327bf`。Windows 快照的 `course/scripts/rollout.py` 已與該提交的版本核對一致。跑 rollout 前確認 `env_cfg.num_rerenders_on_reset = 5`。上游的修正內容只有這一行。舊 `CLAUDE.md` 的「小組現況」記錄的是 2026-12-08。 [課程修正](https://github.com/HCIS-Lab/physical-ai26-course-project/commit/99327bfdbab576536b0250055b45ba6d5448d718)

## 已完成的正式 Baseline

資料位於 `D:/IsaacSim/Task3/datasets/local/task3_baseline100_v1`，是原始課程控制器在預設收集範圍內的 **100 個成功回合，共 242,500 幀**。每回合約 2,425 幀，前置及腕部相機均為 640×480、60 fps。資料還包含 9 維關節位置、8 維動作、積木位置與光線。WSL 檢查了全部回合的索引和數值，兩台相機各抽查每回合三幀。預設起始位置的 2×2 覆蓋診斷中，三種積木都是 4/4 格。

正式模型是 LeRobot ACT，使用 ImageNet 預訓練的 ResNet-18、256 維 Transformer、3 層 encoder、1 層 decoder 和 VAE。以種子 `1000`、batch size 12 訓練 20,000 步。模型每次預測 50 步，正式 baseline 每次執行 25 步再重新推論。

| 要查的項目 | 檔案相對於 D:/IsaacSim/Task3 |
|---|---|
| 收集批次、種子與來源 | `collection100/manifest.json` |
| 逐回合讀回與覆蓋 | `verification/task3_baseline100_v1/dataset_readback.json`、`verification/task3_baseline100_v1/object_pose_report.log` |
| 訓練紀錄 | `logs/task3_act_baseline100_v1.log` |
| 最終權重與有效設定 | `training/task3_act_baseline100_v1/checkpoints/020000/pretrained_model` |

`model.safetensors` 的 SHA-256 為 `823FC378F81402AA7D977E329094CB00BE9461F75BBA2A658CA1F76502F25833`。模型目錄內的 `config.json`、`train_config.json` 及處理器檔案提供可重現的完整設定。

## 評測與已確認的差異

兩組正式評測都用種子 `2417`、4 個並行環境和每組 20 回合。`id` 指積木位置來自預設收集範圍。它使用本機 `evaluation/task3_local_id_eval.py`，沿用課程公開場景的光線與入盒判定。`public` 直接使用課程 `course/eval/toy_blocks_collection_eval.py`。

| 實驗 | 預設位置 | 公開場景 | 結果目錄相對於 evaluation |
|---|---:|---:|---|
| ACT 25 步，原相機重設 | 0/20 | 0/20 | `task3_act_baseline100_v1` |
| ACT 25 步，重設後多渲染 5 次 | 0/20 | 0/20 | `task3_act_baseline100_resetfix_v1` |
| ACT 5 步，重設後多渲染 5 次 | 0/20 | 0/20 | `task3_act_baseline100_horizon5_v1` |

相機修正前後，權重雜湊一致，兩組起始條件各配對 20/20。修正後位置覆蓋仍是預設組 20/20、公開組 0/20。正式評測的原始證據是各目錄的 `id.jsonl`、`public.jsonl`、`results.json` 與覆蓋比對報告。

- **光線。** 示範的亮度配置為 4,500–5,500，色溫 5,300–5,900 K。預設位置組沿用公開評測的 2,500–8,000 與 3,000–6,500 K，實際 20 回合中有 2 回合亮度在示範範圍、5 回合色溫在範圍、0 回合兩項都在範圍。報告中的位置覆蓋只判斷位置軸。
- **控制阻尼。** `toy_blocks_collection.py` 的示範控制器在 `get_action` 寫入阻尼 10，正式評測手臂關節使用預設阻尼 4。光線和阻尼會各自用受控實驗檢查。
- **動作模仿。** 用 5 個訓練回合中的 180 個錄製觀測重跑推論，夾爪開合方向符合 180/180，抓取階段首步的 7 維關節目標平均絕對誤差約 0.027 rad。這個數字來自已錄畫面。閉迴路要另外看模型自己造成的物體移動與三塊入盒結果。原始數據在 `evaluation/task3_act_baseline100_v1/diagnostics/offline_action_check.json`。

## 背景對照與重現

光線及阻尼診斷的 `diagnose_act/run.ps1` 先用正式預設位置條件跑 4 回合，再只對齊光線。如果第二組 0/4，第三組再對齊示範阻尼。三組使用同一 checkpoint、種子與入盒規則。原條件已完成 0/4。其中索引 1 的回合曾將綠色和藍色兩塊放進盒內，紅色未在取樣點高過起始高度。其餘三回合的第一筆夾閉指令距離最近的積木約 12–16 cm，這三回合的積木取樣峰值都維持在起始高度。原條件摘要已從完整軌跡重建。進度在 `evaluation/task3_act_baseline100_v1/diagnostics/status.txt`。完成的組別會寫出 `<case>_episodes.jsonl`、`<case>_summary.json`、`<case>.jsonl` 與 `<case>_rollout.log`。軌跡每 6 步採樣，記錄每塊積木高度、盒內狀態、手與積木水平距離、夾爪位置及指令。用相同索引的物件初始座標核對組間配對，再從軌跡找首次夾閉、積木抬高和入盒發生的時刻。

**診斷最終結果（2026-12-10 01:23 完成）**：只對齊光線為 0/4，光線加阻尼（`write_joint_damping_to_sim(10)`）也是 0/4。兩組都沒有任何積木被抬起。第一次夾閉時，手和最近積木的水平距離分別為 1.3–13.1 cm 與 1.2–16.7 cm。原條件索引 1 曾放進兩塊，但同一起始條件在兩個對齊組都沒有抬起積木。光線與阻尼都不能解釋失敗。

短動作實驗由 `baseline100_act_horizon5/run.ps1` 管理，已於 2026-12-10 01:18 完成：兩組都是 0/20，起始條件 20/20 配對。光線與阻尼診斷排在它之後執行。它沿用 20,000 步權重與相機修正，使用 `--policy_action_horizon 5` 覆蓋推論設定。60 Hz 下，重新看相機的間隔從約 0.42 秒縮為 0.083 秒。光線與阻尼的診斷設定留在診斷執行器，這組沿用正式評測場景。結果在 `evaluation/task3_act_baseline100_horizon5_v1/results.json`，其中包含修正後 25 步的對照數字、5 步結果和配對起始條件的回合數。

在 Windows PowerShell 可讀取最新證據。

~~~powershell
$r = 'D:/IsaacSim/Task3'
Get-Content "$r/evaluation/task3_act_baseline100_v1/diagnostics/status.txt"
Get-Content "$r/baseline100_act_horizon5/status.json" -Raw | ConvertFrom-Json
Get-Content "$r/evaluation/task3_act_baseline100_horizon5_v1/results.json" -Raw
~~~

手動重現前先確認背景程序已釋放 Isaac Sim。下列指令重跑短動作的預設位置組。公開場景組把 `$task` 換成 `"$r/course/eval/toy_blocks_collection_eval.py"`。省略 `--policy_action_horizon 5` 會使用 checkpoint 的 25 步預設值。這裡使用評測用的權重副本，因為課程載入器可能整理其 `config.json` 相容欄位。

~~~powershell
$r = 'D:/IsaacSim/Task3'
Set-Location $r
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
$task = "$r/evaluation/task3_local_id_eval.py"
$ckpt = "$r/evaluation/task3_act_baseline100_resetfix_v1/checkpoint"
& 'D:/IsaacSim/5.1.0/python.bat' "$r/run_task3_rollout.py" --task $task --policy_checkpoint_path $ckpt --seed 2417 --eval_rounds 20 --num_envs 4 --policy_action_horizon 5
~~~

每次會印出獨立的 `course/outputs/rollout/<timestamp>.jsonl`。在 WSL 用課程 `scripts/store.py compare` 跑位置比對，以相同 store 與各組的相應 spec 為準。

~~~bash
cd /home/user/physical_final/physical-ai26-course-project
source .venv/bin/activate
base=/mnt/d/IsaacSim/Task3
store="$base/verification/task3_baseline100_v1/stores/task3_baseline100_v1"
spec="$base/verification/task3_baseline_seed456_v1/object_pose_id_default_diagnostic.ttl"
run="$base/evaluation/task3_act_baseline100_horizon5_v1/id.jsonl"
python scripts/store.py compare --store "$store" --spec "$spec" --rollout-log "$run" --no-save --no-figures
~~~

公開場景使用同目錄的 `object_pose_public_diagnostic.ttl` 和 `public.jsonl`。若報告指出位置覆蓋未達標，`compare` 可回傳 1，仍應檢查產出的覆蓋數與警告。

## Claude 接手驗證

1. 先讀兩項背景狀態。`failed` 時用對應 coordinator 和 rollout 日誌找出失敗階段。評測程序尚在跑時，以已封存的回合數報告進度。
2. 驗證 5 步與 25 步載入同一份權重，兩組各有 20 個結束回合，並核對 `matching_initial_conditions`。只有配對的回合能直接逐筆比對。聚合結果以成功數與分母呈現。
3. 先用光線和阻尼軌跡定位夾起、搬運或入盒的差異，再決定是否調整資料或訓練。每個診斷條件只有 4 回合，適合定位問題。若 5 步仍是 0，報告應保留這個結果與軌跡觀察。
4. 後續若測試資料分布改善，用固定的正式評測條件重跑。評估位置覆蓋效果時，可在 100 回合總量下替換部分原分布示範，並保留獨立的評測起始條件。光線、阻尼或訓練步數的調整各自記錄，以利辨識影響。

## Claude 接手後的檢查（2026-12-10）

背景工作已全部結束（5 步實驗 01:18，光線與阻尼診斷 01:23）。結束後沒有程序佔用 Isaac Sim。

- **示範資料符合官方成功判定。** 取每回合最後一幀的積木位置，套用課程 `toy_blocks_collection_eval.py` 的盒內範圍，100/100 回合三塊都在盒內。State Machine 自己的判定範圍比官方寬，但這批資料不受影響。每回合固定 2,425 幀，因為 State Machine 的各階段是固定時長，三塊合計 2,430 步。
- **離線動作要和「複製目前狀態」比較。** State Machine 的動作是目前關節角加一小步 IK（每步笛卡兒位移上限 1.8 cm）。全資料集的 `|action[:7] − state[:7]|` 平均只有 0.0136 rad，所以單看首步誤差約 0.02 rad，無法判斷模型是否學到東西。Recorder 的觀測與動作都在 pre-step 記錄，兩者對齊，這個基準成立。
- **動作序列離線檢查。** 腳本為 `diagnose_act/offline_chunk_check.py`，結果在 `evaluation/task3_act_baseline100_v1/diagnostics/offline_chunk_check.json`。抽樣包括 10 個訓練回合（索引 0, 11, …, 99），以及 3 個未參與訓練的 pilot 回合（`task3_pilot_seed123_v1`）。每回合在 7 個操作階段各取 2 點，合計 420 + 126 個樣本。影像解碼與 LeRobot 解碼器逐像素相同，前後處理器與 rollout 相同。

| Checkpoint | 訓練 首步 MAE（複製狀態 0.0124） | 訓練 第 25 步 MAE（複製狀態 0.0507） | 第 25 步方向 cos | 未見回合 首步 / 第 25 步 |
|---|---:|---:|---:|---:|
| 5k | 0.0219 | 0.0220 | 0.89 | 0.0212 / 0.0239 |
| 10k | 0.0198 | 0.0214 | 0.88 | 0.0201 / 0.0231 |
| 15k | 0.0185 | 0.0211 | 0.88 | 0.0194 / 0.0229 |
| 20k | 0.0177 | 0.0201 | 0.88 | 0.0185 / 0.0218 |

單位為 rad，取 7 個手臂關節的平均。「首步」是動作序列第 0 步，「第 25 步」是每次推論執行的最後一步。

解讀分為事實與推論：

1. 事實：模型抓到移動的大方向。第 25 步誤差遠低於複製狀態，方向 cos 為 0.88。但首步比複製狀態差，20k 時只有 29%（訓練）與 26%（未見）的樣本贏過它，近距離精度不足。
2. 事實：最弱的是抓取階段。第 25 步 MAE 為 0.028–0.030，幾乎等於複製狀態的 0.033–0.038，方向 cos 只有 0.48–0.55。接近階段的首步也比複製狀態差（0.019–0.021 對 0.014–0.015）。夾爪開合方向在整段序列中約 98.8% 正確。
3. 推論：較像訓練不足，而不是過擬合。未見回合與訓練回合的差距只有約 0.001 rad，誤差從 5k 到 20k 單調下降，20k 時仍在下降。訓練只跑約 1 個 epoch（log `epch:0.99`）。延長訓練能否讓 rollout 脫離 0%，仍需實測。
4. 推論：離線誤差換算到手末端約為公分等級（未用 FK 精算），但閉迴路第一次夾閉離積木 8–28 cm。這表示偏離示範分布後誤差持續累積，而離線檢查看不到這一段。

建議下一步：用同一設定延長訓練（例如 100k 步，以約 6.5 step/s 估計需 4.3 小時），用同一套離線檢查確認誤差是否繼續下降，再跑預設位置 20 回合。若仍是 0，再考慮在收集時對執行動作注入擾動、仍記錄 State Machine 的乾淨動作，讓示範包含修正行為（DART 類做法），或在 rollout 使用 ACT temporal ensembling。

## 延長訓練（2026-12-10 01:40 啟動，使用者已同意）

`baseline100_act_long/run.ps1` 是獨立背景程序，PID 寫在 `coordinator.pid`。流程依序為：訓練 100k 步、對 10 個 checkpoint 跑離線檢查、用 100k 權重跑預設位置 20 回合（種子 2417，4 個並行環境，執行 25 步）。進度看 `baseline100_act_long/status.json`，各階段依序是 `training`、`offline_check`、`evaluation_id`、`done`，失敗時為 `failed`。

- 和 baseline 的差異只有 `steps`（20k → 100k）、`save_freq`（5k → 10k）、`job_name` 與 `output_dir`。這是比對兩份訓練 log 開頭的完整設定後確認的。第 250 步 loss 與 baseline 同為 10.755。
- 預估時間：訓練約 4 小時 20 分（6.4 step/s），離線檢查約 5–10 分，Rollout 約 15 分。
- 輸出位置：`training/task3_act_baseline100_long_v1/`、`logs/task3_act_baseline100_long_v1.log`（UTF-8）、`evaluation/task3_act_baseline100_long_v1/`（`offline_chunk_check.json`、`checkpoint/`、`id.jsonl`）、`logs/rollout_task3_act_baseline100_long_v1_id.log`。
- 中斷後重新執行 `run.ps1`，會從最後一個完整 checkpoint 接續，已完成的階段會跳過。
- 訓練期間 GPU 被占用，不要同時啟動 Isaac Sim 或其他訓練。

### 結果（2026-12-10 06:17 完成）

流程全部完成，`status.json` 為 `done`，錯誤 log 為空。訓練 4 小時 22 分（01:40–06:02），離線檢查 1 分鐘，Rollout 14 分鐘。100k 權重的 SHA-256 為 `EFD524D1…DE9AD3`（全文見 `status.json` 的 `model_hash`）。

**Rollout（預設位置 ID eval，種子 2417，20 回合）：2/20 成功（10%）**。成功的是第 6、13 回合，Isaac Sim log 為 `outputs\rollout\20261210-060433.jsonl`，副本為 `evaluation/task3_act_baseline100_long_v1/id.jsonl`。和 20k 的 0/20 用的是同一個 eval 檔、種子與回合數，可以直接比較。但樣本很少：2/20 的 95% Wilson 區間約為 3%–30%，和 0/20 的 Fisher 雙尾檢定 p ≈ 0.49，**還不能算統計上確定的進步**。兩個成功回合的光線（5002/4023、7356/5460）沒有明顯規律。

訓練 loss：10k 為 0.122，20k 為 0.068，50k 為 0.043，100k 為 0.032，到最後仍緩慢下降。

離線檢查（同一套樣本，單位 rad，7 個手臂關節平均）：

| Checkpoint | 訓練 首步 MAE（複製狀態 0.0124） | 訓練 第 25 步 MAE（複製狀態 0.0507） | 第 25 步方向 cos | 未見回合 首步 / 第 25 步 |
|---|---:|---:|---:|---:|
| 10k | 0.0197 | 0.0213 | 0.88 | 0.0197 / 0.0227 |
| 20k | 0.0177 | 0.0204 | 0.87 | 0.0185 / 0.0220 |
| 30k | 0.0121 | 0.0133 | 0.93 | 0.0130 / 0.0153 |
| 40k | 0.0130 | 0.0140 | 0.92 | 0.0132 / 0.0146 |
| 50k | 0.0093 | 0.0100 | 0.97 | 0.0101 / 0.0113 |
| 60k | 0.0087 | 0.0092 | 0.97 | 0.0089 / 0.0102 |
| 70k | 0.0077 | 0.0079 | 0.98 | 0.0075 / 0.0084 |
| 80k | 0.0068 | 0.0084 | 0.98 | 0.0069 / 0.0091 |
| 90k | 0.0066 | 0.0073 | 0.98 | 0.0067 / 0.0085 |
| 100k | 0.0063 | 0.0073 | 0.99 | 0.0069 / 0.0090 |

1. 事實：本次 20k 的數字和原 baseline 20k（0.0177 / 0.0201）幾乎相同，可重現。
2. 事實：從 30k 起首步誤差低於複製狀態。100k 時 85% 的訓練樣本贏過複製狀態（20k 時 28%），夾爪方向一致率 99.8%。
3. 事實：100k 各階段（訓練樣本）首步 / 第 25 步 MAE 與複製狀態比較：
   - 抓取：首步 0.0111 對 0.0110，幾乎相同；第 25 步 0.0105 對 0.0331，cos 0.95（20k 時只有 0.48–0.55）。
   - 放開：首步 0.0077 對 0.0069，略差。
   - 其餘階段：首步 0.004–0.006，都明顯優於複製狀態。
4. 推論：80k 以後未見回合的誤差持平在 0.0085–0.0091，訓練誤差仍小幅下降，接近飽和。再延長訓練的效益可能有限。
5. 推論：離線誤差降到約三分之一，閉迴路只從 0/20 升到 2/20。這表示主要瓶頸已從「訓練不足」轉為閉迴路誤差累積，或某些精度要求高的階段（抓取、放開）。
6. 未知：`id.jsonl` 只記錄成功或失敗，看不到失敗回合放進了幾塊、卡在哪個階段。要做失敗分類，需要另外跑帶影像或狀態紀錄的診斷 rollout（已於下一節完成）。
7. 尚未執行：100k 權重在公開評測（`eval/toy_blocks_collection_eval.py`）的成績。

## 100k 失敗診斷（2026-12-10 12:51–13:33）

目的：確認失敗主因是資料量不足、光線、手臂阻尼，還是其他因素。三組使用同一份 100k 權重和 ID eval，種子 2417，每組 20 回合、4 個並行環境，起始位置逐回合相同，成功判定未改。每組只改一個因素。

| 組別 | 改動 | 成功 | 第一塊（綠）就抓空的回合 | 抓空後卡住的中位數時間 |
|---|---|---:|---:|---:|
| original | 無（重跑） | 1/20 | 14/20 | 32 秒 |
| damping | 每步寫入阻尼 10，與示範控制器相同 | 1/20 | 15/20 | 38 秒 |
| light | 光線改成示範範圍 | 3/20 | 11/20 | 20 秒 |

同條件下，06:03 那次是 2/20，這次是 1/20，表示模擬並非完全可重現。三組的差異都在雜訊範圍內。

工具與輸出（相對於 `D:/IsaacSim/Task3`）：
- 協調器：`diagnose_long/run.ps1`。
- 軌跡記錄：`run_task3_diagnostic_v2.py`。每 6 步記錄一次手、積木、夾爪與關節，另外標記每回合的開始與結束。
- 分析腳本，都在 `diagnose_long/`：`analyze_traces.py`、`grasp_pose_check.py`、`descent_path_check.py`、`offline_grasp_fk.py`、`dataset_idle_check.py`。
- 結果：`evaluation/task3_act_baseline100_long_v1/diagnostics/`，含 `<case>.trace.jsonl`、`<case>_episodes.jsonl`、`failure_analysis.*`、`grasp_pose.*`、`descent_path.*`、`offline_grasp_fk.json`。
- 手的位置由 Franka 正向運動學（FK，modified DH）計算，與模擬器的 `panda_hand` 位置相比誤差為 0.00 cm。

事實：

1. **失敗集中在抓取。** 三組合計 40/60 回合在第一塊綠色積木就抓空。抓空時夾爪完全閉合（0.000 m），抓到時為 0.032 m。藍色圓柱幾乎都抓得到。紅色三角的抓取點在 x 方向偏了約 4–5 cm。抓起來的積木幾乎都放進盒內，搬運與放置不是瓶頸。
2. **抓空後不會恢復。** 夾爪一直閉著，手幾乎不動，直到 60 秒到時。示範中沒有抓空的情況，也沒有重試的範例。
3. **示範的抓取位置極為一致。** 綠色積木閉合時，手相對積木的 xy 在 100 回合中只差約 ±1 mm（dx −0.3、dy −0.8 cm）。Rollout 抓到時的 dy 在 −0.9 到 +0.3 cm，抓空時 ≤ −1.6 cm。可容許的誤差大約只有 ±0.7 cm。
4. **離線預測夠準。** 在示範畫面上，綠色積木抓取前 50 幀，模型命令的手部目標與示範只差 0.2–0.4 cm（RMS），偏差 ≤0.1 cm，訓練回合與未見回合相同。夾爪閉合時機只差 1–2 步。紅色離線已有約 +1 cm 的 x 偏差。
5. **閉迴路的路徑和示範不同。** 示範先在積木正上方停好，到第 250 幀才開始垂直下降，下降過程 xy 只變動約 2 mm。Rollout 在第 150–190 步就開始下降，比示範早 60–100 步。下降起點的 xy 分散約 ±1 cm，是示範的 10 倍；下降過程 dy 又多漂了約 0.8 cm。阻尼 10 讓下降起點延後到第 192 步，但抓取偏差仍在。
6. 示範資料中，手臂幾乎沒有長時間靜止，靜止幀只占 0.4%。所以「長時間停頓讓模型卡住」這個假設不成立。

推論：

- 主因不是資料量，也不是光線或阻尼。100 回合示範是幾乎相同的標準軌跡，模型學會了這條軌跡，在示範狀態下夠準。但閉迴路一旦偏離約 1 cm，就進入示範從未出現的狀態，模型不會修正，抓取時偏差超過容許範圍，抓空後也不會重試。
- 再加同樣分布的示範，主要只能改善第 4 點那種已經很小的離線誤差，對閉迴路偏移幫助有限。需要的是讓示範包含偏離後的修正（DART 類擾動、抓空後重試），或讓閉迴路更貼近示範（temporal ensembling、收集時使用與評測相同的阻尼）。
- 阻尼不一致會讓手臂移動變快，但單獨修正不足以解決問題。

## Step 0：Temporal ensembling、公開評測、正式 Spec（2026-12-10 14:06–14:37）

使用者核准的計畫見 `CLAUDE.md` §13。這一步不重訓，只改推論設定並補齊評測。

| 組別 | 權重 | 場景 | 推論 | 成功 |
|---|---|---|---|---:|
| te_id | 100k，`temporal_ensemble_coeff=0.01`、`n_action_steps=1` | ID（收集位置、評測光線） | 每步預測一段，指數加權平均 | **12/20** |
| public | 100k 原設定 | 公開評測（`course/eval`，未改） | 每 25 步預測一段 | 0/20 |

同樣的 ID 條件下，原本每 25 步推論一次的設定是 2/20 與 1/20（見上兩節）。種子 2417，4 個並行環境。

工具與輸出（相對於 `D:/IsaacSim/Task3`）：
- 協調器：`step0/run.ps1`。TE 權重副本在 `evaluation/task3_act_baseline100_long_te_v1/checkpoint`，只改 `config.json` 兩個欄位，`model.safetensors` 與 100k 相同。
- 結果：`evaluation/task3_act_baseline100_long_te_v1/id_eval/`、`evaluation/task3_act_baseline100_long_v1/public_eval/`，各含 `trace.jsonl`、`episodes.jsonl`、`rollout.log`、`result.txt`，`frames/` 為第 0 輪每 240 步的前、腕相機截圖。
- 失敗分析：`evaluation/task3_act_baseline100_long_te_v1/analysis/`（`failure_analysis.*`、`grasp_pose.*`）。

事實：
1. TE 的 8 次失敗分成兩類，各 4 次。一類是第一塊綠色積木抓空（閉合時偏 1.3–1.7 cm），之後在 6–12 cm 外反覆閉合，沒有重試。另一類是綠、藍都放進盒內，紅色三角抓空（偏 4.7–5.6 cm）。
2. 公開評測 20 回合沒有任何一次夾閉，手臂大多停住（中位數 37 秒）。
3. 正式 spec 的 `compare`（`verification/formal_v1/compare_*.log`）：ID 20 回合的位置都在覆蓋內，TE 成功 12/20；公開評測 20 回合三塊都在覆蓋外，0/20。光線方面，ID 的 TE 回合在覆蓋格內成功 5/6，覆蓋外 7/14，樣本很少。

正式 spec（`my_specs/`，理由寫在檔頭）：
- 位置：每塊積木的區域取「收集範圍 ∪ 公開評測範圍」，往外取整到格線，每格約 5 cm，每格至少 3 回合。
- 光線：評測全範圍，強度 2500–8000、色溫 3000–6500 K，3×3 格，每格至少 3 回合。
- Baseline 100 回合覆蓋：綠 4/24、藍 4/6、紅 6/24 格，光線 2/9 格。驗證結果在 `verification/formal_v1/`。
- 這一版 `store.py verify --json` 在加入光線軸時會序列化失敗。報告與 findings 仍會寫出，所以只用 log。

推論：
- TE 把閉迴路的抖動平均掉，ID 成功率大幅提升（2/20 → 12/20，同條件 Fisher 單尾 p ≈ 0.0011）。但剩下的失敗仍是「抓空後不會重試」，和紅色積木的系統性偏差。
- 公開評測的失敗與位置、光線覆蓋不足一致：積木全在示範從未出現的位置，模型連靠近都沒有。這是 Iteration 2 擴大收集範圍要處理的問題。

## Iteration 1 準備：強化狀態機（2026-12-10）

- `task3_robust_sm.py`：繼承課程狀態機的目標點、抓取偏移與 IK 步長，改為逐環境時間軸。
  - 擾動：執行端加 OU 過程的笛卡兒偏移（xy 標準差 1 cm、z 0.5 cm、相關時間 40 步，80% 回合啟用，強度 ×0.5–1.5）。只在懸停、接近前段、搬運、下放前段加入。Recorder 記錄的 `action_manager.action` 保持乾淨標籤，做法是替換 `arm_action` 這個 term 的 `process_actions`。
  - 對準（v4）：接近時 xy 誤差在 3 mm 內全速下降，超過 8 mm 停止下降（v3 曾放寬到 15/30 mm，見下方 pilot）。
  - 抓取時機（v2 起，v4 定案）：接近階段在「已觸底且 xy < 10 mm」時結束（至少 60 步，最多 200 步）。v1 固定 100 步，手還沒到位就照時間閉合，16 回合中自然抓空 18 次。
  - 重試：抓取後手指開度 < 1.5 cm，或抬升後積木升高 < 8 cm，就張開夾爪、升到 12 cm 再接近，每塊最多 2 次。
  - 刻意抓空：每塊第一次抓取有 20% 機率把執行端抓取點沿手指寬度方向偏 3 cm。
    - v2 起，這段的標籤照專家行為：夾爪保持張開、繼續對準。執行端則真的閉合，作法是也替換 `gripper_action` 的 `process_actions`。
    - 這次抓取結束後一律重試，即使偏移後碰巧夾到（綠色橋形較長），標籤序列才一致。
  - 其他：懸停與搬運時長 ±20% 抖動；不寫阻尼 10，與評測相同；每回合上限 3,300 步，低於評測的 3,600 步。
  - 每回合統計寫到 `TASK3_SM_LOG`。
- `run_task3_robust.py`：收集啟動器。`TASK3_COLLECT_LAYOUT=recording|wide`，wide 依 `my_specs` 區域與評測光線。
- `collection_robust/collect.ps1`（分批收集，`-PilotAttempts` 為試跑）與 `collection_robust/finalize.py`（合併、讀回、官方盒內檢查、`my_specs` 驗證）。在 Baseline 上，官方盒內檢查為 100/100，與先前一致。
- `pipeline/run.ps1`：收集 → 合併驗證 → 訓練（`pipeline/train.sh`，與 baseline 同配方）→ 建 TE 副本 → 追蹤評測。各階段已完成就跳過。
- 離線假環境測試（不用模擬器）確認時間軸、重試與紀錄邏輯可跑完。

Pilot（`pilot/`，資料只供檢查，不拿來訓練；`pilot/analyze_sm.py <name>` 匯總）：

| 版本 | 範圍 | 成功 | 重試（誘發／總數） | 備註 |
|---|---|---:|---|---|
| v1 | recording | 15/16 | 12/30 | 固定時長接近，自然抓空多 |
| v2 | wide | 12/16 | 4/4 | 第 0 輪有積木掉下桌，整輪中止；其餘 12/12。接近階段全數逾時 200 步（見上，v3 修正） |
| v3 | recording | 11/16 | 10/19 | 門檻 15/30 mm 時手帶著約 2 cm 偏差觸底，接近階段仍全數逾時，有 4 回合撞到 3,300 步上限 |

v3 的接近統計顯示，接近目標點本來就在手部可達位置下方約 8 cm：指尖碰到桌面高度時，`panda_hand` 仍比目標高約 8 cm。所以 z 到位判定永遠不成立。課程狀態機也是這樣，它靠固定時長結束接近。v4 的改法：
- 門檻恢復 3/8 mm。
- 到位判定改為「至少 60 步、近 10 步 z 變化 < 2 mm（已觸底）、xy 誤差 < 10 mm」，最多 200 步。

v4 沒有另跑 pilot，直接用正式收集的第一批監看。

### Iteration 1 收集結果與官方盒內問題（2026-12-10 15:34–17:51）

- `task3_robust100_v1`：30 輪、120 次嘗試，狀態機判定成功 101 筆（84%），取前 100 筆，共 276,622 幀；每回合 2,565–3,167 幀，中位數 2,748。第 001 批用 v4，之後用 v5。
- 誘發抓空 75 次、重試共 86 次；100 筆中 48 筆含重試。
- Coverage 與 Baseline 相同（同為 recording 範圍）：綠 4/24、藍 4/6、紅 6/24，光線 2/9。
- **盒內檢查的誤報**（17:44 發現，18:20 查清）：
  - `finalize.py` 用最後一幀檢查官方盒內條件，只有 89/100 通過（Baseline 100/100）。不通過的 11 筆（episode 10、15、17、20、28、31、35、57、68、82、88）都是藍色積木落在盒座標 y −0.096 到 −0.120，超出 −0.0959。
  - 但這個檢查**假設盒子固定在初始位置** (3.0, 0.8)。資料集只記錄三塊積木的位置，沒有記錄盒子。
  - **盒子其實會動**：`storage_box` 是 0.1 kg 的動態剛體。官方 `toys_in_box` 用的是盒子當下的實際位姿。
  - 證據 1：狀態機 v6 在存檔時用盒子實際位姿套官方判定，補收的第 0 輪 4/4 通過。但用固定盒位檢查同一批資料，有 3 筆不通過，藍色 y 為 −0.104 到 −0.119，而且最後 120 幀都沒有變化。
  - 證據 2：首末幀對照（`analysis/figures/box_check_extra_ep0.png`）可以看到盒子被推動並轉了角度。v1 的 100 筆最後一幀總表（`analysis/figures/box_check_v1_last_00_49.png`、`..._50_99.png`；被標記的 11 筆另見 `box_check_v1_flagged.png`）中，沒有積木落在桌面。各回合的盒子位置與朝向差異很大（例如 ep 23、31、35）。
  - 結論：這 11 筆是檢查方法造成的誤報，資料本身沒有問題。限制：v1 沒有記錄盒子位姿，無法以數值重算官方判定，只有目視證據。
  - 落點分布（固定盒位座標）仍可參考：藍色 y 平均／標準差 Baseline −0.063／0.006，robust −0.076／0.020。擾動讓落點散開，盒子也被推得更多。
- **處理過程**（17:51–18:20）：
  - 17:51 誤以為是真失敗。停掉 `queue/run.ps1` 與訓練（只到 2,394 步，沒有 checkpoint）。舊紀錄改名為 `logs/task3_act_robust100_v1_aborted.log`、`pipeline/task3_act_robust100_v1_aborted.status.json`。
  - 狀態機升到 v6：
    - `success_mask` 另外以盒子實際位姿套用官方 `toys_in_box`，兩者都過才保存。這和官方判定完全一致，所以保留。
    - SM log 每輪記錄 `sm_success`、`official`、`box_shift_mm`、`box_yaw_deg`，盒子位移從 round 開始時起算。
    - 擾動設定不變。
    - 離線假環境測試（`sm_mock_test.py`）：盒子平移 2 cm、轉 10° 時，官方判定正確擋下盒外的那一筆，位移記為 20 mm、10°。
  - 用 v6 補收了 11 筆（`task3_robust100_v2_extra`，種子 3101，16 次嘗試，存 15 筆）。之後發現上述誤報，`rebuild.py` 因固定盒位檢查而中止。**不再使用** `task3_robust100_v2_extra` 與 `rebuild.py`。
  - `finalize.py` 的固定盒位檢查保留，在輸出中註明它只是參考值。
  - Iteration 1 改回使用原本的 `task3_robust100_v1`（100 筆）。

## 總排程（`queue/run_v3.ps1`，2026-12-10 18:20 啟動）

- 15:34 的 `queue/run.ps1` 已停。
- 17:53 的 `queue/run_v2.ps1`：補收完成，但重建因上述誤報而中止。它接著跑 Baseline 重評（18:16 起），之後跳過 Iteration 2 並結束。
- `run_v3.ps1` 先等 v2 與 `kit.exe` 都結束，再依序執行下列步驟。

一次只跑一項 GPU 工作，各階段已完成就跳過，可中斷後重跑。進度在 `queue/status.txt`（逐行附加）、`queue/run_v3.out.log` 與 `pipeline/<run>.status.json`。

1. **Iteration 1**：
   - `pipeline/run.ps1 -Dataset task3_robust100_v1 -Run task3_act_robust100_v1`。
   - ACT 100k，配方與 baseline 相同。
   - 評測 `id_te`、`public_te` 各 50 回合，另加 `id_chunk` 20 回合。
   - 預估：訓練約 4.5 小時、評測約 1.5 小時。
2. **Baseline 重評**（v2 已完成，18:16–19:45）：同一份 100k 權重加 TE，ID 24/50、公開 0/50。
   - ID 失敗 26 筆：綠色首抓偏 1.2–2.3 cm 抓空 15 筆（之後多在離積木 5–14 cm 處亂夾或停住）；綠、藍放好後紅色偏 4.3–5.7 cm 抓空 11 筆。成功的綠抓偏 0.4–1.5 cm，紅抓偏 0.1–4.0 cm。
   - 公開：50 回合都沒夾閉，手臂停住的時間中位數 48.5 秒。
   - `store.py compare`：位置 ID 50/50 在覆蓋內、公開 0/50。光線在覆蓋內 6/16、覆蓋外 18/34，光線不是失敗主因。
   - 輸出：`evaluation/task3_act_baseline100_long_v1/{id_te,public_te,analysis}`（`analysis/eval_report.sh` 產生）。
   - 19:46 起 `run_v3` 進入 Iteration 1 訓練。
3. **Iteration 2**：
   - wide 範圍收 200 筆（`task3_robust_wide200_v1`，v6 狀態機，種子 4001 起）。
   - 和 `task3_robust100_v1` 合併成 `task3_robust_wide300_v1`（`collection_robust/merge.py`）。
   - ACT 150k，評測 `id_te`、`public_te` 各 50 回合。
   - 預估：收集約 4–5 小時（官方過濾會多刷掉一些）、訓練約 6.5 小時、評測約 1.5 小時。
   - 這是原排程的預估。12/11 排程暫停，第二輪尚未啟動。

評測一律使用種子 2417、4 個並行環境、追蹤器 `run_task3_diagnostic_v2.py`，條件與成功判定都不改。輸出在 `evaluation/<run>/<label>/`。若要停止，先停 `queue/coordinator_v3.pid` 的 PowerShell，再處理正在跑的子程序。

- wide 的起始位置涵蓋 spec 區域：綠 x 3.216–3.484、y 0.815–0.998。光線涵蓋評測範圍：強度 2968–7712、色溫 3208–6480 K。
- 回合長約 2,900–3,050 幀。較早完成的環境會停在盒子上方，直到整輪結束。
- 錄影抽幀（`pilot/extract_frames.py`）的雙相機畫面與夾爪狀態正常。
