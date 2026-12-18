```markdown
[English](README.md) | **繁體中文**

# Morigo

**一個從零開始打造的小型語言模型，幫助你了解現代 LLM 及其訓練方式。**

Morigo 是一個 decoder-only Transformer 模型，並附帶一套完整的小規模 LLM 訓練管線，涵蓋 byte-level BPE 分詞器訓練、資料預處理、預訓練、全參數或 LoRA 監督式微調、KV-cached 生成，以及互動式對話。

本專案的程式碼優先考量清晰度與可檢視性，而非基準測試效能。32M 的設定適用於受控實驗，而非用來與生產級模型競爭。

## 架構
Morigo 採用 pre-normalization、RMSNorm、RoPE、grouped-query attention、per-head QK RMSNorm、SwiGLU、tied input/output embeddings、causal masking 與 KV cache。`BaseModel` 建立 embeddings、decoder stack、masks 與最終 normalization。`BaseForCausalLM` 加上語言模型頭、loss 與生成邏輯。

訓練採用 next-token prediction。設為 `-100` 的 labels 會被 loss 忽略。預訓練監督所有非 padding 的 token；SFT 僅監督 assistant 回應。

### 符號說明
  B          = 批次大小                        (平行處理的序列數量)\
  L          = 序列長度                        (每個序列的 token 數; ≤ max_seq_len)\
  V          = 詞彙表大小                      (token ID 的數量)\
  D          = d_model                         (隱藏維度)\
  N          = Transformer 層數 \
  H          = 查詢注意力頭數 \
  K          = 鍵/值頭數                       (GQA)\
  HD         = 頭維度                          (注意 H * HD = D)\
  ffn_hidden = MLP 中間維度                    \
  rope_theta = RoPE 基底頻率                   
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
### 參數量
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


## 模型設定

| 設定 | 詞彙表 | 嵌入維度 | 層數 | 注意力頭數 | KV 頭數 | 上下文長度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `configs/morigo_tiny_32m.json` | 16,000 | 512 | 8 | 8 | 4 | 512 |

## 專案結構

```text
morigo/
|-- configs/                 模型設定
|-- data/
|   |-- rawdata/             原始 .txt 或 .jsonl 資料
|   `-- tokenized/           準備好的訓練資料
|-- tokenizer/               訓練好的分詞器產物
|-- output/                  檢查點與複製的分詞器檔案
|-- scripts/
|   |-- import_hf.py         資料集下載與轉換
|   |-- train_tokenizer.py   Byte-level BPE 分詞器訓練
|   |-- prepare_pretrain.py  文件對齊的預訓練資料準備
|   |-- train_pretrain.py    基礎模型預訓練
|   |-- train_sft.py         全參數或 LoRA SFT
|   |-- chat.py              生成與互動式對話
|   |-- model_base.py        Transformer 與生成實作
|   |-- lora.py              LoRA 包裝與合併邏輯
|   |-- dataset.py           預訓練與 SFT 資料集
|   |-- chat_format.py       對話模板與僅 assistant 的標籤
|   |-- trainer_utils.py     檢查點、最佳化器、dtype 與工具
|   `-- raw.py               原始文字讀取器
|-- requirements.txt
`-- README.md
```

## 安裝設定

我使用 Python 3.12 與針對 CUDA 12.8 建置的 PyTorch wheel 訓練 `morigo-tiny-32m`。在我的 NVIDIA RTX 5050（8 GB VRAM）上，我選擇 CUDA 12.8 wheel，因為此 GPU 需要 `sm_120` 支援。你應選擇與自己 GPU 及驅動相符的 wheel。在我的環境中，一個完整 epoch 花不到一小時。

```powershell
pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

若僅使用 CPU：

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

驗證環境：

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## morigo-tiny-32m 完整訓練流程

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

預訓練資料來源包含 `tinystories-zh`、`tinystories-en`、`wikipedia-zh`
與 `wikitext2-en`。SFT 資料來源為 `alpaca-zh` 與 `dolly-en`。
`import_hf.py` 每次下載一個來源。每個輸出都會有一個
`.meta.json` 檔案，內含來源、授權、語言與匯入設定。

>在發布資料或訓練好的檢查點之前，請先檢閱資料集的授權條款。

### 2. 訓練分詞器

```powershell
python scripts/train_tokenizer.py `
  --input data/rawdata/pretrain/tinystories_zh.jsonl data/rawdata/sft/alpaca_zh.jsonl `
  --output-dir tokenizer/morigo_tiny_32m `
  --vocab-size 16000 `
  --min-frequency 2 `
  --max-seq-len 512
```

Morigo 使用 byte-level BPE，因此能編碼任意 UTF-8 文字。不過其學到的合併品質仍取決於分詞器訓練語料。

前七個 ID 為保留字：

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

這會寫出：

| 檔案 | 內容 |
| --- | --- |
| `tokens.bin` | 展平的小端序 `uint32` token ID |
| `lengths.npy` | 每個樣本的長度，包含 BOS 與 EOS |
| `metadata.json` | 分詞器路徑、序列長度、樣本/來源計數與 packing 中繼資料 |

`lengths.npy` 記錄每個樣本的長度，並以 BOS/EOS 包裹。例如清單 `[54, 678, 345, ...]` 表示第一個樣本的原始句子有 52 個 token，加上開頭的 1 個 BOS 與結尾的 1 個 EOS，總長度為 54。另一方面，`tokens.bin` 包含分詞器產生的所有 token ID，依樣本順序展平，dtype 為小端序 `uint32`。例如第一個長度為 54 的樣本在 `tokens.bin` 中形如 `[1, 45, 25, ..., 2]`：開頭的 `1` 是 BOS，結尾的 `2` 是 EOS，中間的值是該句子的 token ID。每個樣本都以 1 開頭、以 2 結尾。

Padding 之後由 `PretrainDataset` 加入，它同時會建立 attention mask，並將 padding 的 labels 改為 `-100`。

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

一次最佳化器步驟最多處理 `batch_size x grad_accum` 個樣本，此範例為 32 個樣本。梯度檢查點可降低活化記憶體，代價是額外計算。

在整個訓練過程中，模型權重會存成 `step_*.pt` 檢查點；例如 `step_0000100.pt` 表示模型已完成 100 次最佳化器更新。每次更新消耗 `batch-size × grad-accum = 4 × 8 = 32` 個樣本；因此到 step 100 時，模型總共看過 3,200 個樣本。對 `morigo_tiny_32m` 而言，Base 參數量為 31,793,664；因此到 step 100 時，Base 的 31.8M 參數已歷經 100 次更新。

注意，預訓練資料已由 `prepare_pretrain.py` 分詞完成；此處的 `--tokenizer` 用於驗證相容性、解碼除錯樣本、打包分詞器檔案，並記錄於檢查點中；而 SFT 會在啟動時讀取原始 JSONL 並於 `SFTDataset` 內分詞，因此 `--tokenizer` 是實際編碼所必需，且兩個階段必須使用完全相同的分詞器。


### 5. 執行 SFT

```powershell
python scripts/train_sft.py `
  --config configs/morigo_tiny_32m.json `
  --init-checkpoint output/morigo_tiny_32m/latest.pt `
  --data data/rawdata/sft/alpaca_zh.jsonl `
  --tokenizer tokenizer/morigo_tiny_32m/tokenizer.json `
  --output-dir output/morigo_tiny_32m_sft `
  --epochs 1 `
  --learning-rate 1e-5 `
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

使用 `--lora-rank 0` 可進行全參數 SFT。全參數 SFT 會更新整個模型、使用更多記憶體，且不會產生 `lora.pt` 或 `merged.pt`。

### 6. 對話

```powershell
python scripts/chat.py `
  --checkpoint output/morigo_tiny_32m_sft/merged.pt `
  --tokenizer tokenizer/morigo_tiny_32m/tokenizer.json `
  --device cuda `
  --temperature 0.7 `
  --top-k 40 `
  --top-p 0.9
```

在互動模式下，使用 `/clear` 重設對話，使用 `exit` 結束。

## 資料格式

預訓練 JSONL 每行一個文件。純 `.txt` 檔案也支援；以空行或 `<|endoftext|>` 分隔文件。

```json
{"text":"A language model learns to predict the next token."}
```

SFT JSONL 使用 `conversations` 或 `messages` 陣列：

```json
{"conversations":[{"role":"system","content":"You are a concise assistant."},{"role":"user","content":"What is tokenization?"},{"role":"assistant","content":"Tokenization converts text into token IDs."}]}
```

支援的角色有 `system`、`user` 與 `assistant`。System 訊息為選填。Padding 與 prompt 的 token 會從 SFT loss 中排除，且在截斷後沒有 assistant 目標的樣本會被略過。

`train_sft.py` 一次只接受一個 SFT 檔案。訓練前請先將相容的紀錄合併成單一 JSONL 檔案，或分階段微調。

## 檢查點

| 產物 | 說明 |
| --- | --- |
| `step_XXXXXXX.pt` | 每 `--save-interval` 步儲存一次的可續訓完整檢查點 |
| `latest.pt` | 在 epoch 完成或 `--max-steps` 正常完成時儲存的完整檢查點 |
| `lora.pt` | 僅含 LoRA 張量與中繼資料的 adapter-only 檔案 |
| `merged.pt` | 已將 LoRA 折入基礎權重的推論檢查點 |

完整檢查點包含模型權重、AdamW 狀態、scaler 狀態、模型設定、epoch、global step 與分詞器路徑。它們很大，因為 AdamW 會為每個可訓練參數保留兩個額外的狀態張量。

按下 `Ctrl+C` 或關閉 CLI 時，`latest.pt` 不會自動儲存。任何已寫出的 `step_*.pt` 檢查點仍可使用，並可透過 `--resume` 續訓。

LoRA SFT 會載入預訓練的 `morigo_tiny_32m/latest.pt`，凍結 32M 基礎權重，只訓練全新的 LoRA adapters。於檢查點間隔時會儲存：
- `step_*.pt`：Base + LoRA + 最佳化器狀態
- `lora.pt`：adapter-only 張量

正常完成 / epoch 時會寫出：
- 最終 `latest.pt`：Base + 最終 LoRA + LoRA 最佳化器狀態
- 最終 `lora.pt`：adapter-only 張量
- `merged.pt`：可供推論的合併權重

SFT 的 `latest.pt` 包含基礎模型與 adapters，但其最佳化器狀態僅涵蓋可訓練的 LoRA 參數，因此通常比完整預訓練的 `latest.pt` 小。`merged.pt` 是從 SFT 的 `latest.pt` 產生，而非將 `latest.pt` 與 `lora.pt` 相加。合併後 LoRA 模組會變成普通的線性層。`merged.pt` 不含最佳化器或 scaler 狀態，因為它僅供推論使用。`lora.pt` 為 adapter-only，無法單獨供 `chat.py` 使用；請使用 SFT 的 `latest.pt` 或 `merged.pt`。

## 結果

模型訓練後的回應很可能內容上是無意義的。以僅 32M 參數加上 10 萬篇只看過一次（1 epoch）的童話故事而言，能產生流暢、沒有亂碼的完整中文句子，並知道用「謝謝，我很好」和「我是一個好朋友」接話，已經是能期待的最佳表現。它給人「講話像童話、停不下來」的印象，來自其訓練資料只有童話故事：預訓練使用 `TinyStories-Zh-2M`，因此它的整個知識世界充滿「願望、朋友、仙女與幸福」，不含百科或常識知識。SFT 只跑了 1 epoch + LoRA：它只學會「在回答位置講中文」，但尚未可靠學會「講完一句就輸出 `<end>` 停下」，所以會一直生成到 `max_new_tokens` 才被截斷。

實際最多新生成的 token 數為：`min(max_new_tokens, max_seq_len - prompt_len)`。

## 常見問題

| 問題 | 檢查 |
| --- | --- |
| CUDA 無法使用 | 安裝與已安裝 GPU 及驅動相符的 PyTorch wheel |
| 準備好的資料不一致 | 使用 `--overwrite` 重新執行 `prepare_pretrain.py` |
| 分詞器詞彙表不匹配 | 準備、訓練與推論使用同一個分詞器 |
| `Ctrl+C` 後沒有 `latest.pt` | 從最新的 `step_*.pt` 續訓，或使用較小的儲存間隔 |
| 對話輸出嘈雜或重複 | 用更多、更好的資料訓練，然後調整 temperature 與抽樣 |
```