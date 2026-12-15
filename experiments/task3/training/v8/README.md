# Task 3 V8 積木入箱訓練流程

使用 Linux 或 WSL、NVIDIA GPU、Python 3.11、LeRobot 0.4.4 與支援 AV1 的 PyAV。下方命令從課程專案根目錄執行。GitHub 只提供教學和程式，資料由管理者私下提供。請先取得讀取權限或完整的本機資料包，勿將權杖、示範或訓練權重提交到 Git。

## 1. 啟用環境

已有課程一般環境時可跳過安裝。第一次安裝先備妥 uv 和 FFmpeg，再執行 `make install-gen`。模型訓練與資料讀取都在一般環境操作。

```bash
source .venv/bin/activate
if [ -d .venv/ffmpeg-7/lib ]; then
  export LD_LIBRARY_PATH="$PWD/.venv/ffmpeg-7/lib:${LD_LIBRARY_PATH:-}"
fi
python -c 'import av, torch, importlib.metadata as m; print(m.version("lerobot"), av.__version__, torch.cuda.is_available())'
export GUIDE="$PWD/experiments/task3/training/v8"
```

最後一個值應為 `True`。如果從 Hugging Face 下載整個資料庫而沒有 Git 專案，請在同等的 LeRobot 環境中將 `GUIDE` 設為下載後的 `$DATASET_ROOT/training`。

## 2. 取得資料

**已經有本機檔案**時，把 `DATASET_ROOT` 指到訓練集根目錄，裡面應直接包含 `meta/info.json`、`data/` 和 `videos/`。若收到兩個 ZIP，分開解壓以保留兩份 verification 資料夾。

**從私有 Hugging Face 下載**時，請使用有讀取權限的帳號，向資料管理者取得完整的資料庫 ID。登入時只把權杖貼到本機提示欄。

```bash
hf auth login
hf auth whoami
read -rp '訓練資料庫 ID (owner/name) > ' TRAIN_ID
export DATASET_ROOT="$PWD/datasets/task3_v8_team_train"
hf download "$TRAIN_ID" --repo-type dataset --local-dir "$DATASET_ROOT"
```

若要做獨立驗證，再另外下載驗證集。

```bash
read -rp '驗證資料庫 ID (owner/name) > ' VAL_ID
export VAL_ROOT="$PWD/datasets/task3_v8_team_val"
hf download "$VAL_ID" --repo-type dataset --local-dir "$VAL_ROOT"
```

訓練集已包含先前 203 筆示範，其中也包括最早的 100 筆。請勿再次合併舊資料。兩個資料夾各自使用 LeRobot 的內部 train 索引，驗證資料夾仍然只能用來評估。

## 3. 驗檔及讀取測試

Hugging Face 版本根目錄有 `SHA256SUMS`。若是舊版 ZIP，先在解壓縮後的資料集目錄執行 `sha256sum -c ../verification/SHA256SUMS`，然後省略下方的 `--hash`。

```bash
python "$GUIDE/check_data.py" "$DATASET_ROOT" --role train --hash
# 有下載獨立驗證集時才執行下一行
python "$GUIDE/check_data.py" "$VAL_ROOT" --role val --hash
```

檢查會核對回合數、幀數及 60 Hz 取樣率，抽查開始、中間、結尾的 640 × 480 前鏡頭與手腕鏡頭、9 維狀態、8 維動作和文字。模型只用兩個影像、`observation.state`、`action`，有語言輸入時再取 `task`。物件座標、顏色屬性和照明數值只供資料診斷。

## 4. 先試跑，再正式訓練

```bash
# 顯示實際命令，不啟動訓練
bash "$GUIDE/train.sh" diffusion --dry-run
# 兩步測試，確認能讀取影像、計算梯度及保存 checkpoint
STEPS=2 BATCH=2 WORKERS=0 bash "$GUIDE/train.sh" act
```

確認最後顯示 `End of training`，再選一行執行正式訓練。以下是起始設定，模型間要比較新舊資料時，請固定各模型原本的設定，僅替換資料與正規化統計。

```bash
BATCH=4 STEPS=100000 bash "$GUIDE/train.sh" diffusion
BATCH=2 STEPS=100000 bash "$GUIDE/train.sh" smolvla
BATCH=4 STEPS=100000 bash "$GUIDE/train.sh" act
```

| 模型 | 本範例設定 |
|---|---|
| ACT | chunk 50、執行 25 步、隱藏維度 256、編碼器 3 層、解碼器 1 層 |
| Diffusion | 沿用 LeRobot 0.4.4 的 Diffusion 預設設定 |
| SmolVLA | 載入預訓練視覺語言骨幹，沿用預設凍結策略。首次啟動可能需下載骨幹，與組員之前的解凍實驗分開記錄 |

可用 `BATCH`、`STEPS`、`WORKERS`、`SEED` 和 `OUTPUT` 調整。預設分別為 4、100000、2、1000 和 `outputs/train/task3_v8_模型_時間`。顯存不足先減少 BATCH。每 10,000 步及最後一步保存 checkpoint。啟動腳本關閉模型上傳、W&B 和訓練中的模擬評估，已有輸出目錄時會拒絕覆寫。

## 5. 續訓與比較結果

若原訓練目錄仍在、資料路徑未變且有完整 checkpoint，使用該次訓練自己的設定和優化器狀態。把第一行替換為原執行目錄。

```bash
RUN=outputs/train/原執行目錄
lerobot-train --config_path="$RUN/checkpoints/last/pretrained_model/train_config.json" --resume=true
```

驗證時使用**訓練集**的正規化統計。驗證集未涵蓋所有位置格，且沒有藍色圓柱的重抓案例。若要比較任務成功率，另以相同起始位置、光照、指令與推論設定，在模擬器分別測公開及原始收集範圍。記錄完整回合數、三塊同時入箱次數、綠塊已閉爪未提起次數、綠藍已入箱而未完成次數。兩步試跑及離線動作誤差都不能當作入箱成功率。
