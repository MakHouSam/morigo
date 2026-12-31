[English](README.md) | **繁體中文**

# Morigo

**一個從零開始建構的小型語言模型，協助你學習現代 LLM 與其訓練方式。**

![morigo logo](assets/logo.png)

Morigo 是一個僅解碼器 Transformer，具備端到端訓練流程：位元組級 BPE 分詞、資料準備、預訓練、全參數或 LoRA SFT，以及 KV 快取生成。

## 選擇哪個工作流程？

| 目標 | 工作流程 | 資料 | 預期結果 |
| --- | --- | --- | --- |
| 驗證完整流程 | **快速開始**（`morigo-tiny-32m`） | TinyStories-Zh + Alpaca-Zh | 確認每個階段都能執行。聊天輸出可能重複或離題。 |
| 訓練簡單對話 | **主要工作流程**（`morigo-tiny-64m`） | MiniMind 預訓練 + SFT 資料 | 經過較長訓練後可進行簡單問答。 |

兩個工作流程使用相同的模型與訓練程式碼。快速開始是流程檢查；它不打算能好好聊天。如果你想評估簡單對話，請使用主要工作流程。

## 架構

Morigo 是一個僅解碼器 Transformer，具備前置歸一化、RMSNorm、RoPE、分組查詢注意力（GQA）、逐頭 QK RMSNorm、SwiGLU、綁定的輸入/輸出嵌入、因果遮罩，以及 KV 快取生成。`BaseModel` 建構嵌入、解碼器堆疊、遮罩與最終歸一化。`BaseForCausalLM` 加入語言模型頭、損失與生成邏輯。

訓練使用下一詞元預測。標籤設為 `-100` 會被忽略。預訓練監督每個非填充詞元；SFT 僅監督助理詞元。

### 符號說明
  B          = 批次大小                    （平行處理的序列數量）\
  L          = 序列長度                    （每個序列的詞元數量；≤ max_seq_len）\
  V          = 詞彙表大小                  （詞元 ID 的數量）\
  D          = d_model                      （隱藏維度）\
  N          = Transformer 層數 \
  H          = 查詢注意力頭數量 \
  K          = 鍵/值頭數量                 （GQA）\
  HD         = 頭維度                      （注意 H * HD = D）\
  ffn_hidden = MLP 中間維度                \
  rope_theta = RoPE 基礎頻率               

此圖為兩個配置共用；圖中顯示的值是 32M 配置的範例。
```
                         ┌──────────────────────────────┐
                         │         input_ids x          │
                         │      [B, L]  (token IDs)     │
                         │  B = batch, L = seq length   │
                         └──────────────┬───────────────┘
                                        │
                                        ▼
                         ┌──────────────────────────────┐
                         │     model.embed_tokens       │
                         │     V → D                    │
                         │     [B, L, D]                │
                         │  V = vocab size (16000)      │
                         │  D = hidden dim (512)        │
                         │  Params: V * D               │
                         └──────────────┬───────────────┘
                                        │
                                        ▼
        ╔══════════════════════════════════════════════════════╗
        ║                 Transformer Layer × N                ║
        ║                                                      ║
        ║   x [B, L, D] ──► input_layernorm (RMSNorm, D)       ║
        ║                        │       [B, L, D]             ║
        ║                        ▼                             ║
        ║   ┌─────────────────────────────────────────────┐    ║
        ║   │  Self-Attention (GQA)                       │    ║
        ║   │  q_proj: D → H×HD     (query heads)         │    ║
        ║   │  k_proj: D → K×HD     (key/value heads)     │    ║
        ║   │  v_proj: D → K×HD                           │    ║
        ║   │  RoPE (rope_theta=10000)                    │    ║
        ║   │  causal mask                                │    ║
        ║   │  softmax(QKᵀ/√HD) · V                       │    ║
        ║   │  o_proj: H×HD → D                           │    ║
        ║   └─────────────────────────────────────────────┘    ║
        ║          │                                           ║
        ║          ▼                                           ║
        ║   x = x + attn_out    [B, L, D]   (residual)         ║
        ║          │                                           ║
        ║          ▼                                           ║
        ║   post_attention_layernorm (RMSNorm, D)              ║
        ║          │                                           ║
        ║          ▼                                           ║
        ║   ┌─────────────────────────────────────────────┐    ║
        ║   │  MLP (SwiGLU)                               │    ║
        ║   │  gate_proj: D → ffn_hidden                  │    ║
        ║   │  up_proj:   D → ffn_hidden                  │    ║
        ║   │  down_proj: ffn_hidden → D                  │    ║
        ║   │  out = down(silu(gate(x)) * up(x))          │    ║
        ║   └─────────────────────────────────────────────┘    ║
        ║          │                                           ║
        ║          ▼                                           ║
        ║   x = x + mlp_out     [B, L, D]   (residual)         ║
        ║                                                      ║
        ╚══════════════════════════════════════════════════════╝
                                        │
                                        ▼
                         ┌──────────────────────────────┐
                         │   model.norm (RMSNorm)       │
                         │   [B, L, D]                  │
                         └──────────────┬───────────────┘
                                        │
                                        ▼
                         ┌──────────────────────────────┐
                         │   lm_head (tied w/ embed)    │
                         │   D → V                      │
                         │   [B, L, V]                  │
                         │  V = vocab size (16000)      │
                         │  Params: 0 (tied)            │
                         └──────────────┬───────────────┘
                                        │
                                        ▼
                         ┌──────────────────────────────┐
                         │      logits [B, L, V]        │
                         │  each position scores over   │
                         │  the V vocabulary tokens     │
                         └──────────────────────────────┘

```
### 參數數量（morigo-tiny-32m）
```
========================================================================================================
 Model: morigo-tiny-32m
 Architecture: BaseForCausalLM
 Config: D=512, H=8, K=4, HD=64, layers=8, ffn_hidden=1408, vocab=16000, max_seq_len=512, rope_theta=10000.0
 Tied embeddings: True
 Batch: 16, Seq_len: 32
========================================================================================================
Layer                                       Output Shape                         Params
--------------------------------------------------------------------------------------------------------
input_ids                                   [16, 32]                                  0

Embedding
  model.embed_tokens                        [16, 32, 512]                     8,192,000
  lm_head (tied with embed_tokens)          [16, 32, 16000]                           0

Per transformer layer (layer 0 shown; layers 1–7 have identical shapes)
  model.layers.0.input_layernorm            [16, 32, 512]                           512
  model.layers.0.self_attn.q_proj           [16, 8, 32, 64]                     262,144
  model.layers.0.self_attn.k_proj           [16, 4, 32, 64]                     131,072
  model.layers.0.self_attn.v_proj           [16, 4, 32, 64]                     131,072
  model.layers.0.self_attn.o_proj           [16, 32, 512]                       262,144
  model.layers.0.post_attention_layernorm   [16, 32, 512]                           512
  model.layers.0.mlp.gate_proj              [16, 32, 1408]                      720,896
  model.layers.0.mlp.up_proj                [16, 32, 1408]                      720,896
  model.layers.0.mlp.down_proj              [16, 32, 512]                       720,896

  Per-layer total                                                             2,950,144

All layers
  8 * 2,950,144                                                              23,601,152

Final norm
  model.norm                                [16, 32, 512]                           512

Total
  8,192,000 + 23,601,152 + 512                                               31,793,664
========================================================================================================
Total params                                                                 31,793,664
Trainable params                                                             31,793,664
Non-trainable params                                                                  0
========================================================================================================
```

`morigo-tiny-32m` 有 31,793,664 個參數。`morigo-tiny-64m` 有 63,912,192 個參數。

## 模型配置

| 配置 | 參數 | 詞彙表 | d_model | 層數 | 注意力頭 | KV 頭 | FFN 隱藏層 | 上下文 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `configs/morigo_tiny_32m.json` | 31,793,664 | 16,000 | 512 | 8 | 8 | 4 | 1,408 | 512 |
| `configs/morigo_tiny_64m.json` | 63,912,192 | 6,400 | 768 | 8 | 8 | 4 | 2,432 | 768 |


## 儲存庫結構

```text
morigo/
|-- assets/                    Images
|-- configs/                   Model configurations
|-- data/
|   |-- rawdata/               Raw .txt or .jsonl data
|   `-- tokenized/             Prepared training data
|-- tokenizer/                 Trained tokenizer artifacts
|-- output/                    Checkpoints and copied tokenizer files
|-- scripts/
|   |-- import_hf.py           Dataset download and conversion
|   |-- train_tokenizer.py     Byte-level BPE tokenizer training
|   |-- prepare_pretrain.py    Document-aligned pretraining data preparation
|   |-- clean_minimind_sft.py  Filter MiniMind SFT into Morigo chat format
|   |-- train_pretrain.py      Base-model pretraining
|   |-- train_sft.py           Full-parameter or LoRA SFT
|   |-- chat.py                Generation and interactive chat
|   |-- model_base.py          Transformer and generation implementation
|   |-- lora.py                LoRA wrappers and merge logic
|   |-- dataset.py             Pretraining and SFT datasets
|   |-- chat_format.py         Chat template and assistant-only labels
|   |-- trainer_utils.py       Checkpoints, optimizer, dtype, and utilities
|   `-- raw.py                 Raw-text readers
|-- requirements.txt
`-- README.md
```

## 設定

**我的訓練機器：** NVIDIA RTX 5050（8 GB VRAM）與 16 GB 系統記憶體。

我使用 Python 3.12 與 CUDA 12.8 的 PyTorch wheel，因為此 GPU 需要 `sm_120` 支援。請選擇符合你自己 GPU 與驅動程式的 wheel。

```powershell
pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

僅 CPU：

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

驗證環境：

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

### 我的參考執行

以下是我 `morigo-tiny-64m` 訓練執行的設定與耗時。

| 階段 | 資料 | 時間 | 備註 |
| --- | --- | --- | --- |
| 分詞器 | `pretrain_t2t_mini.jsonl` 的前 500,000 份文件，依檔案順序 | 數分鐘 | 6,400 詞元詞彙表；未打亂，且此前綴幾乎沒有英文 |
| 預訓練 | 整個 `pretrain_t2t_mini.jsonl`，約 615.51M 詞元 | 2,106.2 分鐘（約 35.1 小時） | 已打亂；持續 4.5k-5.5k 詞元/秒 |
| SFT | 從清理後的 `sft_t2t_mini.jsonl` 取 100,000 個有效樣本 | 136.2 分鐘（約 2.3 小時） | 已打亂 |

預訓練加上 SFT 約需 37.4 小時。產生的模型能處理簡單對話。32M 快速開始總計約需 2 小時，僅適合作為流程檢查。

## 快速開始（32M 流程檢查）


### 1. 下載資料

```powershell
python scripts/import_hf.py --list
```

中文資料集範例：

```powershell
python scripts/import_hf.py `
  --source tinystories-zh `
  --output data/rawdata/pretrain/tinystories_zh.jsonl `
  --max-records 100000

python scripts/import_hf.py `
  --source alpaca-zh `
  --output data/rawdata/sft/alpaca_zh.jsonl `
  --max-records 100000
```

可用的預訓練來源為 `tinystories-zh`、`tinystories-en`、`wikipedia-zh` 與 `wikitext2-en`；SFT 來源為 `alpaca-zh` 與 `dolly-en`。`import_hf.py` 一次下載一個來源，並寫入 `.meta.json` 檔案，包含來源、授權、語言與匯入設定。

> 發布資料或訓練檢查點前，請檢閱資料集授權。

### 2. 訓練分詞器

```powershell
python scripts/train_tokenizer.py `
  --input data/rawdata/pretrain/tinystories_zh.jsonl data/rawdata/sft/alpaca_zh.jsonl `
  --output-dir tokenizer/morigo_tiny_32m `
  --vocab-size 16000 `
  --min-frequency 2 `
  --max-seq-len 512
```

前七個 ID 為保留：

```text
0 <pad>   1 <bos>   2 <eos>   3 <system>
4 <user>  5 <assistant>       6 <end>
```

### 3. 準備預訓練資料

```powershell
python scripts/prepare_pretrain.py `
  --input data/rawdata/pretrain/tinystories_zh.jsonl `
  --tokenizer tokenizer/morigo_tiny_32m/tokenizer.json `
  --output-dir data/tokenized/morigo_tiny_32m `
  --max-seq-len 512 `
  --overwrite
```

這會寫入：

| 檔案 | 內容 |
| --- | --- |
| `tokens.bin` | 扁平化的小端序 `uint32` 詞元 ID |
| `lengths.npy` | 每個樣本的長度，包含 BOS 與 EOS |
| `metadata.json` | 分詞器路徑、序列長度、樣本/來源計數與打包中繼資料 |

`lengths.npy` 記錄每個樣本的長度，並以 BOS/EOS 包裹。例如，列表 `[54, 678, 345, ...]` 表示第一個樣本的原始句子有 52 個詞元，加上開頭 1 個 BOS 與結尾 1 個 EOS，總長度為 54。另一方面，`tokens.bin` 包含分詞器產生的所有詞元 ID，依樣本順序扁平化，dtype 為小端序 `uint32`。例如，長度為 54 的第一個樣本在 `tokens.bin` 中呈現為 `[1, 45, 25, ..., 2]`：開頭的 `1` 是 BOS，結尾的 `2` 是 EOS，中間的值是句子的詞元 ID。每個樣本都以 1 開頭並以 2 結尾。`PretrainDataset` 稍後會加入填充、建立注意力遮罩，並將填充標籤改為 `-100`。

### 4. 預訓練

```powershell
python scripts/train_pretrain.py `
  --config configs/morigo_tiny_32m.json `
  --data-dir data/tokenized/morigo_tiny_32m `
  --tokenizer tokenizer/morigo_tiny_32m/tokenizer.json `
  --output-dir output/morigo_tiny_32m `
  --epochs 1 `
  --learning-rate 3e-4 `
  --batch-size 4 `
  --grad-accum 8 `
  --device cuda `
  --dtype bfloat16 `
  --grad-checkpointing `
  --save-interval 100 `
  --val-ratio 0.02 `
  --debug
```

一個最佳化器步驟最多處理 `batch_size x grad_accum` 個樣本，此範例為 32 個樣本。梯度檢查點可減少活化記憶體，但會增加額外計算。

在整個訓練執行期間，模型權重會儲存為 `step_*.pt` 檢查點；例如，`step_0000100.pt` 表示模型已完成 100 次最佳化器更新。每次更新消耗 `batch-size × grad-accum = 4 × 8 = 32` 個樣本；因此，到第 100 步時，模型總共看過 3,200 個樣本。對於 `morigo_tiny_32m`，Base 參數數量為 31,793,664；因此，在第 100 步時，Base 31.8M 參數已經歷 100 次更新。

請注意，預訓練資料已由 `prepare_pretrain.py` 分詞；這裡的 `--tokenizer` 用於驗證相容性、解碼除錯樣本、打包分詞器檔案，並記錄在檢查點中；而 SFT 會讀取原始 JSONL，並在啟動時於 `SFTDataset` 內進行分詞，因此 `--tokenizer` 是實際編碼所必需的，且兩個階段必須使用完全相同的分詞器。


### 5. 執行 SFT

```powershell
python scripts/train_sft.py `
  --config configs/morigo_tiny_32m.json `
  --init-checkpoint output/morigo_tiny_32m/latest.pt `
  --data data/rawdata/sft/alpaca_zh.jsonl `
  --tokenizer tokenizer/morigo_tiny_32m/tokenizer.json `
  --output-dir output/morigo_tiny_32m_sft `
  --epochs 1 `
  --batch-size 4 `
  --grad-accum 8 `
  --learning-rate 2e-4 `
  --lora-rank 8 `
  --lora-alpha 16 `
  --device cuda `
  --dtype bfloat16 `
  --grad-checkpointing `
  --save-interval 100 `
  --val-ratio 0.02 `
  --debug
```

使用 `--lora-rank 0` 進行全參數 SFT。全參數 SFT 會更新整個模型、使用更多記憶體，且不會產生 `lora.pt` 或 `merged.pt`。

### 6. 聊天

```powershell
python scripts/chat.py `
  --checkpoint output/morigo_tiny_32m_sft/merged.pt `
  --tokenizer tokenizer/morigo_tiny_32m/tokenizer.json `
  --device cuda `
  --temperature 0.7 `
  --top-k 40 `
  --top-p 0.9
```

在互動模式下，使用 `/clear` 重設對話，使用 `exit` 停止。

## 主要工作流程（64M + MiniMind 資料集）

### 1. 取得 MiniMind 資料集

從 MiniMind 資料集頁面下載檔案：

https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files

將它們放在這裡：

```text
data/rawdata/pretrain/pretrain_t2t_mini.jsonl
data/rawdata/sft/sft_t2t_mini.jsonl
```

- `pretrain_t2t_mini.jsonl`（約 1.2 GB）包含純文字文件，例如 `{"text": "..."}`。
- `sft_t2t_mini.jsonl`（約 1.6 GB）包含對話記錄。部分記錄包含 `reasoning_content`、`tools`、`tool_calls` 或 `role: "tool"`。Morigo 目前的聊天範本僅支援 `system`、`user` 與 `assistant`，因此請在 SFT 前執行 `clean_minimind_sft.py`。

重新散布資料或訓練檢查點前，請檢閱 MiniMind 資料集授權與條款。

### 2. 訓練分詞器

```powershell
python scripts/train_tokenizer.py `
  --input data/rawdata/pretrain/pretrain_t2t_mini.jsonl `
  --output-dir tokenizer/morigo_tiny_64m `
  --vocab-size 6400 `
  --min-frequency 2 `
  --max-seq-len 768 `
  --max-documents 500000
```

若沒有 `--max-documents`，BPE 訓練在為完整語料庫計算文件與配對統計時可能耗盡 RAM。`--max-documents 500000` 可讓記憶體維持在可控範圍，但它會依檔案順序選取前 500,000 份文件，而不是隨機樣本。在此前綴中，幾乎沒有英文出現，即使後續預訓練與 SFT 資料是雙語的。

**未來執行時，請先打亂或抽取具代表性的子集。** 只取前 N 份文件，可能會使分詞器偏向檔案開頭出現的語言或主題。

#### 為什麼模型仍能輸出英文

分詞器將文字轉換為整數 ID；它並不持有模型的語言知識。本次執行使用位元組級 BPE，包含全部 256 個位元組值與 `models.BPE(unk_token=None)`。因此英文仍可被編碼：即使沒有英文合併規則，像 `hello` 這樣的詞會被切成數個小片段，而不是單一詞元。

預訓練與 SFT 確實包含英文。模型學會從那些序列預測下一個英文詞元 ID，而 `tokenizer.decode(...)` 會將預測的 ID 轉回文字。英文較弱，是因為缺少合併規則使英文較不緊湊：每個句子使用更多 768 詞元的上下文，且每個視窗提供的完整範例較少。在打亂的雙語樣本上訓練分詞器，會改善英文詞元效率。
簡而言之，缺少英文並沒有讓英文無法學習；它只是降低了效率。

### 3. 準備預訓練資料

```powershell
python scripts/prepare_pretrain.py `
  --input data/rawdata/pretrain/pretrain_t2t_mini.jsonl `
  --tokenizer tokenizer/morigo_tiny_64m/tokenizer.json `
  --output-dir data/tokenized/morigo_tiny_64m_minimind `
  --max-seq-len 768 `
  --overwrite
```


### 4. 清理 SFT 資料

```powershell
python scripts/clean_minimind_sft.py `
  --input data/rawdata/sft/sft_t2t_mini.jsonl `
  --output data/rawdata/sft/minimind_sft_clean.jsonl `
  --tokenizer tokenizer/morigo_tiny_64m/tokenizer.json `
  --max-seq-len 768 `
  --max-samples 100000
```

`clean_minimind_sft.py` 只保留單純的 `system`/`user`/`assistant` 對話。它會丟棄含有工具或推理欄位、不支援角色，以及長度超過 `max_seq_len` 的記錄，並以蓄水池取樣最多 `max_samples` 個有效記錄。如果你之後想訓練推理或工具呼叫，請擴充聊天範本，並加入保留那些欄位的轉換器，而不是使用此清理器。

### 5. 預訓練

```powershell
python scripts/train_pretrain.py `
  --config configs/morigo_tiny_64m.json `
  --data-dir data/tokenized/morigo_tiny_64m_minimind `
  --tokenizer tokenizer/morigo_tiny_64m/tokenizer.json `
  --output-dir output/morigo_tiny_64m_minimind `
  --epochs 2 `
  --batch-size 4 `
  --grad-accum 8 `
  --learning-rate 5e-4 `
  --min-learning-rate 5e-5 `
  --warmup-ratio 0.02 `
  --val-ratio 0.01 `
  --save-interval 1000 `
  --log-interval 10 `
  --device cuda `
  --dtype bfloat16 `
  --grad-checkpointing `
  --debug
```

### 6. 執行全參數 SFT

```powershell
python scripts/train_sft.py `
  --config configs/morigo_tiny_64m.json `
  --init-checkpoint output/morigo_tiny_64m_minimind/latest.pt `
  --data data/rawdata/sft/minimind_sft_clean.jsonl `
  --tokenizer tokenizer/morigo_tiny_64m/tokenizer.json `
  --output-dir output/morigo_tiny_64m_minimind_sft `
  --epochs 2 `
  --batch-size 4 `
  --grad-accum 8 `
  --learning-rate 1e-5 `
  --min-learning-rate 1e-5 `
  --warmup-ratio 0.03 `
  --weight-decay 0.01 `
  --val-ratio 0.02 `
  --save-interval 1000 `
  --log-interval 10 `
  --lora-rank 0 `
  --device cuda `
  --dtype bfloat16 `
  --grad-checkpointing `
  --debug
```

`--lora-rank 0` 會訓練所有參數。

### 7. 聊天

```powershell
python scripts/chat.py `
  --checkpoint output/morigo_tiny_64m_minimind_sft/latest.pt `
  --tokenizer tokenizer/morigo_tiny_64m/tokenizer.json `
  --device cuda `
  --temperature 0.7 `
  --top-k 40 `
  --top-p 0.9
```

新生成詞元的最大數量為 `min(max_new_tokens, max_seq_len - prompt_len)`。使用 `/clear` 重設對話，使用 `exit` 停止。

## 資料格式

預訓練 JSONL 每行一份文件。亦支援純 `.txt` 檔案；以空白行或 `<|endoftext|>` 分隔文件。

```json
{"text":"A language model learns to predict the next token."}
```

SFT JSONL 使用 `conversations` 或 `messages` 陣列：

```json
{"conversations":[{"role":"system","content":"You are a concise assistant."},{"role":"user","content":"What is tokenization?"},{"role":"assistant","content":"Tokenization converts text into token IDs."}]}
```

支援的角色為 `system`、`user` 與 `assistant`。系統訊息為選填。填充與提示詞元會從 SFT 損失中排除，且截斷後沒有助理目標的樣本會被跳過。

`train_sft.py` 接受一個 SFT 檔案。訓練前請將相容的記錄合併到一個 JSONL 檔案，或分階段微調。

## 檢查點

| 產物 | 說明 |
| --- | --- |
| `step_*.pt` | 每 `--save-interval` 步儲存的完整可續訓檢查點 |
| `latest.pt` | 在 epoch 完成或正常完成 `--max-steps` 執行時儲存的完整檢查點 |
| `lora.pt` | 僅含適配器的檔案，包含 LoRA 張量與中繼資料 |
| `merged.pt` | 將 LoRA 折疊進基礎權重的推論檢查點 |

完整檢查點包含模型權重、AdamW 與 scaler 狀態、設定、epoch、全域步數與分詞器路徑。AdamW 會為每個可訓練參數儲存兩個額外張量，這就是這些檔案很大的原因。`step_0000100.pt` 表示 100 次最佳化器更新；一次更新使用 `batch_size x grad_accum` 個樣本。

`latest.pt` 會在 epoch 之後或正常完成 `--max-steps` 執行後寫入。按下 `Ctrl+C` 後不會自動寫入。請改用現有的 `step_*.pt` 並搭配 `--resume`。

LoRA SFT 會凍結基礎模型，只訓練新的適配器。它的 `latest.pt` 包含基礎模型加上適配器，但 AdamW 只追蹤適配器參數，因此通常比預訓練的 `latest.pt` 小。`lora.pt` 無法單獨由 `chat.py` 載入。`merged.pt` 是從 SFT 的 `latest.pt` 將 LoRA 折疊進基礎權重所建立；它不包含最佳化器或 scaler 狀態。全參數 SFT（`--lora-rank 0`）會寫入 `step_*.pt` 與 `latest.pt`，但不會寫入 `lora.pt` 或 `merged.pt`。

## 常見問題

| 問題 | 檢查 |
| --- | --- |
| CUDA 無法使用 | 安裝符合已安裝 GPU 與驅動程式的 PyTorch wheel |
| 準備的資料不一致 | 使用 `--overwrite` 重新執行 `prepare_pretrain.py` |
| 分詞器詞彙表不符 | 準備、訓練與推論使用相同的分詞器 |
| 分詞器在 `Count pairs` 時因 `memory allocation ... failed` 崩潰 | 文件數量對記憶體而言過多；降低 `--max-documents`（例如 `500000`） |
| MiniMind SFT 含有不支援的角色或工具/推理欄位 | 在 `train_sft.py` 前執行 `clean_minimind_sft.py` |
| 8 GB GPU 在 64M 訓練時記憶體不足 | 使用 `--batch-size 2`、將 `--grad-accum` 加倍，並保持 `--grad-checkpointing` 啟用 |
| 按下 `Ctrl+C` 後沒有 `latest.pt` | 從最新的 `step_*.pt` 續訓，或使用較小的儲存間隔 |
| 聊天輸出雜亂或重複 | 使用更多且更好的資料訓練，然後調整 temperature 與取樣 |