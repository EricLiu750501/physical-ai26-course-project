# Task 3 V8｜用自己的 GPU 訓練積木入箱模型

從這一頁開始即可。推薦先跑 **ACT**。本工具呼叫 LeRobot 0.4.4 的正式訓練器，準備資料、試跑、訓練、續訓及匯出都在同一台電腦完成。訓練與離線驗證不需要 Isaac Sim、Isaac Lab 或課程子模組。**不會上傳資料或權重。**

## 第一次執行

1. 使用 Linux x86_64 或 Windows 的 WSL2 Ubuntu。需要一張支援 CUDA 12.8 的 NVIDIA GPU、可用的驅動、Git 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。在 Linux 終端機確認 `nvidia-smi` 和 `uv --version` 都能執行。建議用 WSL 家目錄下的 SSD，預留至少 60 GB，Diffusion 建議 90 GB 以上。保留更多檢查點會增加用量。
2. 向資料管理者取得 **train** 和 **val** 的 Hugging Face 連結。先用自己的帳號在網頁申請，核准後再下載。只訓練可先申請 train。已有離線包可直接看下方「離線 ZIP」。
3. 在 Bash 執行下列指令。已有相同分支的專案可從設定 `V8` 那行開始。

```bash
git clone --depth 1 --single-branch --branch task3-progress-20261212 \
  https://github.com/fwnt2/physical-ai26-course-project.git
cd physical-ai26-course-project
V8=experiments/task3/training/v8/run.sh
bash "$V8" start act --batch 4 --steps 100000
```

程式會詢問訓練集 ID。網址為 `https://huggingface.co/datasets/組名/資料集名稱` 時，只輸入 `組名/資料集名稱`。也可事先設定 `export TRAIN_ID='組名/資料集名稱'`。需要登入時，**只在 Hugging Face 隱藏輸入欄貼自己的 [Read Token](https://huggingface.co/settings/tokens)**，Git credential 選 `n` 即可。請勿把權杖傳給同學、寫入腳本或提交到 Git。

`start` 會依序完成以下工作。

- 第一次在 `outputs/task3/v8-env` 安裝 Python 3.11、PyTorch 2.7.0 cu128、torchvision 0.22.0、LeRobot、PyAV 等依賴。這個環境和課程的 `.venv` 分開。第一次下載需要網路，也可能下載預訓練骨幹。
- 實算 CUDA 矩陣乘法、顯示可用顯存和磁碟空間。從 Hub 的 `v3.0` 標籤下載需要的資料，或直接讀取已解壓的資料夾。
- 核對發行清單、每個資料檔案的 SHA-256、回合數及幀數。從開頭、中間和結尾試讀正面與手腕兩路 640 × 480 影像、9 維機器人狀態、8 維動作及指令。每次完整檢查會讀取約 22 GB，請等到 `Files verified: 189`。
- 用和正式訓練相同的 batch、模型及 workers 在暫存目錄試跑兩步。確認能保存 checkpoint 後移除暫存試跑，**從第 0 步正式訓練**。請保留終端機或使用 tmux。
- 每 100 步記錄 loss、每 10,000 步和最後一步保存 checkpoint。最後自動產生 ZIP 並印出 `Send this ZIP privately`。

## 要回傳什麼

請私下傳回最後印出的 **模型 ZIP**，並附上 GPU 型號、實際步數、batch 及遇到的問題。有做離線驗證時也請附 `.val-*.json`。無須回傳 24 GB 原始資料或整個 outputs。

```text
outputs/train/<本次名稱>.log
outputs/train/<本次名稱>/
  checkpoints/last/             續訓用，保留在訓練電腦
  <本次名稱>_act_100000_te.zip   給負責模擬評估的同學
```

ZIP 含 `summary.json`、`pretrained_model/` 下的模型權重、設定與前後處理器。原始 checkpoint、optimizer、訓練路徑和 log 留在本機。ACT 的匯出設定啟用 Temporal Ensemble，每步推論，係數 0.01。原始 checkpoint 不變。接收者解壓後，將評估程式的模型路徑指向內層 `pretrained_model`。

## 想改用其他模型

以下指令**擇一**。重開終端機後先回到專案根目錄並重新設定 `V8`。顯存足夠且要對照前一輪 ACT 時，用 `--batch 12 --workers 3 --seed 1000`。小顯存先從 batch 2 開始。

```bash
V8=experiments/task3/training/v8/run.sh
bash "$V8" start act       --batch 12 --workers 3 --steps 100000
bash "$V8" start diffusion --batch 4  --workers 2 --steps 100000
bash "$V8" start smolvla   --batch 2  --workers 2 --steps 100000
```

| 模型 | 起始設定 |
|---|---|
| ACT | chunk 50、訓練設定 n_action_steps 25、隱藏維度 256、編碼器 3 層、解碼器 1 層 |
| Diffusion | 使用 LeRobot 0.4.4 預設值，匯出保留原始推論設定 |
| SmolVLA | 使用預訓練視覺語言骨幹和預設凍結策略。請和解凍骨幹的實驗分開記錄 |

這是單 GPU 流程。指定第二張卡可在命令前加 `CUDA_VISIBLE_DEVICES=1`。預設 seed 為 1000。`--save-freq 5000` 可增加存檔頻率。`--output outputs/train/my_act` 可自訂輸出位置，請選尚未建立的目錄。做新舊資料對照時固定模型、batch、步數、種子及推論設定。

## 離線 ZIP

訓練與驗證分開解壓，保留各自的 `verification/SHA256SUMS`。把路徑換成自己解壓的位置。每個資料集根目錄內應直接看得到 `meta/info.json`、`data/` 和 `videos/`。有完整本機資料時，`start` 會跳過資料集下載及登入。首次安裝環境及下載骨幹仍需要網路。

```bash
V8=experiments/task3/training/v8/run.sh
export DATASET_ROOT="$HOME/task3/train/task3_v8_team_train"
export VAL_ROOT="$HOME/task3/val/task3_v8_team_val"
bash "$V8" start act --batch 4
```

## 分開執行與續訓

只想測試設備，先執行 `setup`、視需要登入、設定 `TRAIN_ID` 或 `DATASET_ROOT`，最後執行 `smoke` 即可。`smoke` 保存獨立的兩步測試，**不會繼續跑 100,000 步**。

```bash
V8=experiments/task3/training/v8/run.sh
bash "$V8" setup
bash "$V8" login                       # 已登入或使用離線包可跳過
read -rp 'Train repo ID > ' TRAIN_ID  # 已有本機資料可跳過
export TRAIN_ID
bash "$V8" smoke act --batch 4 --workers 2
```

以下為各項獨立操作，依需要選用。`train` 會驗檔並直接開始訓練。既有環境若是 Python 3.11、LeRobot 0.4.4 和對應 CUDA 版本，可設定 `export V8_ENV="$PWD/.venv"` 後直接使用 `doctor`、`smoke` 或 `train`。`setup` 會安裝到指定環境。

```bash
bash "$V8" doctor
bash "$V8" download train                    # 需要先設定 TRAIN_ID
bash "$V8" check train
bash "$V8" train act --batch 4 --dry-run      # 本機已有資料時印出底層命令
bash "$V8" train act --batch 4 --steps 100000
```

訓練中斷時，找到終端機 `Run:` 那行顯示的目錄，留在同一台機器、相同路徑。續訓會讀取原設定、權重、優化器與進度。尚未存出第一個完整 checkpoint 時需開新訓練。

```bash
RUN=outputs/train/換成該次的名稱
bash "$V8" resume "$RUN"                  # 接續原先目標
bash "$V8" resume "$RUN" --steps 150000   # 或指定新總步數
bash "$V8" pack "$RUN" --step 50000       # 另外匯出指定步數
bash "$V8" pack "$RUN" --raw              # ACT 匯出不啟用 TE 的版本
```

## 可選的離線驗證

Train 有 1,004 回合，3,076,975 幀，已包含舊版 203 回合。Val 有 106 個獨立回合，322,883 幀。兩者均為 60 Hz。**只用 train 訓練，勿再拼接舊資料。** 驗證沿用模型內的訓練統計，不會用 val 重算正規化。

```bash
read -rp 'Validation repo ID > ' VAL_ID
export VAL_ID
bash "$V8" download val                   # 已有 VAL_ROOT 跳過以上三行
bash "$V8" validate /實際路徑/模型.zip --episodes 8 --frames 8
```

只驗證可信任的模型 ZIP。程式重新載入模型，固定種子抽取不同回合，每段開始前重設策略，逐幀餵入示範影像、機器人狀態和指令，輸出八個動作維度各自的平均絕對誤差。更完整可用 `--episodes 106 --frames 32`。用相同片段比較 checkpoint。這項測試沒有讓機器手臂實際執行預測動作，不能換算成入箱成功率。公開場景與原始場景仍須各自用相同起點、光照及指令，在模擬器統計三塊同時入箱的回合比例。

## 常見問題

| 情況 | 處理方式 |
|---|---|
| 401、403、404 或 GatedRepo | 確認兩份資料的授權、登入帳號、ID 及 v3.0 標籤。可用 `bash "$V8" login` 換帳號。 |
| 下載中斷 | 使用相同 ID 和目錄重新執行 `download train` 或 `download val`。若 Xet 連線反覆失敗，在命令前加 `HF_HUB_DISABLE_XET=1`。 |
| CUDA out of memory | 以新輸出目錄將 `--batch` 降到 2 或 1。`--workers 0` 可減少主記憶體與共享記憶體用量。 |
| GPU 偵測失敗 | 確認 `nvidia-smi` 在同一個終端機可用。WSL2 需在 Windows 安裝相容的 NVIDIA 驅動。 |
| SHA256SUMS 或資料格式錯誤 | 檢查是否指到資料集根目錄、解壓後是否保留 verification、訓練與驗證是否分開。請勿自行跳過驗檔。 |
| 需要舊版環境變數介面 | 在已啟用環境設定 `DATASET_ROOT` 後，仍可用 `BATCH=4 STEPS=100000 bash experiments/task3/training/v8/train.sh act`。此底層入口不會自動驗檔、下載或打包。 |
