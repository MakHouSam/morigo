**English** | [繁體中文](README.zh-MO.md)

# Morigo

**A small language model built from scratch to help you learn how modern LLMs and their training work.**
![morigo logo](assets/logo.png)


Morigo is a decoder-only Transformer with an end-to-end training pipeline:
byte-level BPE tokenization, data preparation, pretraining, full-parameter or
LoRA SFT, and KV-cached generation. 

## Which Workflow?

| Goal | Workflow | Data | Expected result |
| --- | --- | --- | --- |
| Verify the full pipeline | **Quick Start** (`morigo-tiny-32m`) | TinyStories-Zh + Alpaca-Zh | Confirms every stage runs. Chat output may be repetitive or off-topic. |
| Train for simple conversation | **Main Workflow** (`morigo-tiny-64m`) | MiniMind pretraining + SFT data | Simple question answering after a longer training run. |

Both workflows use the same model and training code. The Quick Start is a
pipeline check; it is not intended to chat well. Use the Main Workflow if you
want to evaluate simple conversation.


## Architecture

Morigo is a decoder-only Transformer with pre-normalization, RMSNorm, RoPE,
grouped-query attention (GQA), per-head QK RMSNorm, SwiGLU, tied input/output
embeddings, causal masking, and KV-cached generation. `BaseModel` builds the
embedding, decoder stack, masks, and final normalization. `BaseForCausalLM`
adds the language-model head, loss, and generation logic.

Training uses next-token prediction. Labels set to `-100` are ignored.
Pretraining supervises every non-padding token; SFT supervises assistant tokens
only.

### Symbol legend
  B          = batch size                    (number of sequences processed in parallel)\
  L          = sequence length               (number of tokens per sequence; ≤ max_seq_len)\
  V          = vocabulary size               (number of token IDs)\
  D          = d_model                       (hidden dimension)\
  N          = number of transformer layers \
  H          = number of query attention heads \
  K          = number of key/value heads     (GQA)\
  HD         = head dimension                (note H * HD = D)\
  ffn_hidden = MLP intermediate dimension    \
  rope_theta = RoPE base frequency           

The diagram is shared by both configurations; the values shown inside it are
examples from the 32M configuration.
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
### Parameter Count (morigo-tiny-32m)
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

`morigo-tiny-32m` has 31,793,664 parameters. `morigo-tiny-64m` has 63,912,192
parameters.

## Model Configurations

| Config | Params | Vocabulary | d_model | Layers | Heads | KV heads | FFN hidden | Context |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `configs/morigo_tiny_32m.json` | 31,793,664 | 16,000 | 512 | 8 | 8 | 4 | 1,408 | 512 |
| `configs/morigo_tiny_64m.json` | 63,912,192 | 6,400 | 768 | 8 | 8 | 4 | 2,432 | 768 |


## Repository Layout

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

## Setup

**My training machine:** NVIDIA RTX 5050 (8 GB VRAM) and 16 GB of system RAM.

I used Python 3.12 and the CUDA 12.8 PyTorch wheel because this GPU requires
`sm_120` support. Choose the wheel that matches your own GPU and driver.


```powershell
pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

For CPU only:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Verify the environment:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

### My Reference Run

These are the settings and timings from my `morigo-tiny-64m` training run.

| Stage | Data | Time | Notes |
| --- | --- | --- | --- |
| Tokenizer | First 500,000 documents of `pretrain_t2t_mini.jsonl`, in file order | A few minutes | 6,400-token vocabulary; not shuffled, and this prefix contained almost no English |
| Pretraining | Entire `pretrain_t2t_mini.jsonl`, about 615.51M tokens | 2,106.2 min (about 35.1 h) | Shuffled; sustained 4.5k-5.5k tokens/s |
| SFT | 100,000 valid samples from the cleaned `sft_t2t_mini.jsonl` | 136.2 min (about 2.3 h) | Shuffled |

Pretraining plus SFT took about 37.4 hours. The resulting model could handle simple conversation. The 32M Quick
Start took about 2 hours in total and was useful only as a pipeline check.

## Quick Start (32M Pipeline Check)


### 1. Download data

```powershell
python scripts/import_hf.py --list
```

A Chinese dataset example:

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

Available pretraining sources are `tinystories-zh`, `tinystories-en`,
`wikipedia-zh`, and `wikitext2-en`; SFT sources are `alpaca-zh` and `dolly-en`.
`import_hf.py` downloads one source at a time and writes a `.meta.json` file
with the source, license, language, and import settings.

> Review dataset licenses before publishing data or trained checkpoints.

### 2. Train the tokenizer

```powershell
python scripts/train_tokenizer.py `
  --input data/rawdata/pretrain/tinystories_zh.jsonl data/rawdata/sft/alpaca_zh.jsonl `
  --output-dir tokenizer/morigo_tiny_32m `
  --vocab-size 16000 `
  --min-frequency 2 `
  --max-seq-len 512
```

The first seven IDs are reserved:

```text
0 <pad>   1 <bos>   2 <eos>   3 <system>
4 <user>  5 <assistant>       6 <end>
```

### 3. Prepare pretraining data

```powershell
python scripts/prepare_pretrain.py `
  --input data/rawdata/pretrain/tinystories_zh.jsonl `
  --tokenizer tokenizer/morigo_tiny_32m/tokenizer.json `
  --output-dir data/tokenized/morigo_tiny_32m `
  --max-seq-len 512 `
  --overwrite
```

This writes:

| File | Contents |
| --- | --- |
| `tokens.bin` | Flattened little-endian `uint32` token IDs |
| `lengths.npy` | Length of each sample, including BOS and EOS |
| `metadata.json` | Tokenizer path, sequence length, sample/source counts, and packing metadata |

`lengths.npy` records the length of each sample, with BOS/EOS-wrapped. For example, the list `[54, 678, 345, ...]` means that the first sample's original sentence has 52 tokens, plus 1 BOS at the start and 1 EOS at the end, for a total length of 54. On the other hand, `tokens.bin` contains all token IDs produced by the tokenizer, flattened in sample order, with dtype `uint32` little-endian. For example, the first sample of length 54 appears in `tokens.bin` as `[1, 45, 25, ..., 2]`: the leading `1` is BOS, the trailing `2` is EOS, and the middle values are the sentence's token IDs. Every sample starts with 1 and ends with 2. `PretrainDataset` adds padding later, builds the attention mask, and changes padding labels to `-100`.

### 4. Pretrain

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

One optimizer step processes up to `batch_size x grad_accum` samples, or 32
samples in this example. Gradient checkpointing reduces activation memory at
the cost of extra computation. 

Throughout the training run, model weights are saved as `step_*.pt` checkpoints; for example, `step_0000100.pt` denotes that the model has completed 100 optimizer updates. Each update consumes `batch-size × grad-accum = 4 × 8 = 32` samples; consequently, by step 100 the model has seen 3,200 samples in total. For `morigo_tiny_32m`, the Base parameter count is 31,793,664; thus, at step 100, the Base 31.8M parameters have undergone 100 updates.

Note that pretraining data is already tokenized by `prepare_pretrain.py`; here, `--tokenizer` is used to validate compatibility, decode debug samples, bundle tokenizer files, and record them in checkpoints, while SFT reads raw JSONL and tokenizes it inside SFTDataset at startup, so `--tokenizer` is required for actual encoding, and both stages must use exactly the same tokenizer.


### 5. Run SFT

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

Use `--lora-rank 0` for full-parameter SFT. Full SFT updates the entire model,
uses more memory, and does not produce `lora.pt` or `merged.pt`.

### 6. Chat

```powershell
python scripts/chat.py `
  --checkpoint output/morigo_tiny_32m_sft/merged.pt `
  --tokenizer tokenizer/morigo_tiny_32m/tokenizer.json `
  --device cuda `
  --temperature 0.7 `
  --top-k 40 `
  --top-p 0.9
```

In interactive mode, use `/clear` to reset the conversation and `exit` to stop.

## Main Workflow (64M + MiniMind Datasets)

### 1. Get the MiniMind datasets

Download the files from the MiniMind dataset page:

https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files

Place them here:

```text
data/rawdata/pretrain/pretrain_t2t_mini.jsonl
data/rawdata/sft/sft_t2t_mini.jsonl
```

- `pretrain_t2t_mini.jsonl` (~1.2 GB) contains plain documents such as
  `{"text": "..."}`.
- `sft_t2t_mini.jsonl` (~1.6 GB) contains conversation records. Some records
  include `reasoning_content`, `tools`, `tool_calls`, or `role: "tool"`.
  Morigo's current chat template supports only `system`, `user`, and
  `assistant`, so run `clean_minimind_sft.py` before SFT.

Review the MiniMind dataset license and terms before redistributing the data or
trained checkpoints.

### 2. Train the tokenizer

```powershell
python scripts/train_tokenizer.py `
  --input data/rawdata/pretrain/pretrain_t2t_mini.jsonl `
  --output-dir tokenizer/morigo_tiny_64m `
  --vocab-size 6400 `
  --min-frequency 2 `
  --max-seq-len 768 `
  --max-documents 500000
```

Without `--max-documents`, BPE training can run out of RAM while counting
document and pair statistics for the full corpus. `--max-documents 500000`
keeps memory manageable, but it selects the first 500,000 documents in file
order rather than a random sample. In that prefix, almost no English appeared
even though later pretraining and SFT data were bilingual.

**For future runs, shuffle first or sample a representative subset.** Taking
only the first N documents can bias the tokenizer toward whatever language or
topic appears early in the file.

#### Why the model can still output English

The tokenizer converts text into integer IDs; it does not hold the model's
language knowledge. This run used byte-level BPE with all 256 byte values and
`models.BPE(unk_token=None)`. English was therefore still encodable: without
English merge rules, a word such as `hello` would be split into several small
pieces rather than one token.

Pretraining and SFT did contain English. The model learned to predict the next
English token ID from those sequences, and `tokenizer.decode(...)` turns the
predicted IDs back into text. English was weaker because the missing merges
made English less compact: each sentence used more of the 768-token context and
provided fewer complete examples per window. Training the tokenizer on a
shuffled bilingual sample would improve English token efficiency.
In short, missing English did not make English unlearnable; it made it less
efficient.

### 3. Prepare pretraining data

```powershell
python scripts/prepare_pretrain.py `
  --input data/rawdata/pretrain/pretrain_t2t_mini.jsonl `
  --tokenizer tokenizer/morigo_tiny_64m/tokenizer.json `
  --output-dir data/tokenized/morigo_tiny_64m_minimind `
  --max-seq-len 768 `
  --overwrite
```


### 4. Clean the SFT data

```powershell
python scripts/clean_minimind_sft.py `
  --input data/rawdata/sft/sft_t2t_mini.jsonl `
  --output data/rawdata/sft/minimind_sft_clean.jsonl `
  --tokenizer tokenizer/morigo_tiny_64m/tokenizer.json `
  --max-seq-len 768 `
  --max-samples 100000
```

`clean_minimind_sft.py` keeps only plain `system`/`user`/`assistant`
conversations. It drops records with tool or reasoning fields, unsupported
roles, and records longer than `max_seq_len`, and reservoir-samples up to
`max_samples` valid records. If you later want to train reasoning or tool
calling, extend the chat template and add a converter that preserves those
fields instead of using this cleaner.

### 5. Pretrain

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

### 6. Run full-parameter SFT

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

`--lora-rank 0` trains all parameters.

### 7. Chat

```powershell
python scripts/chat.py `
  --checkpoint output/morigo_tiny_64m_minimind_sft/latest.pt `
  --tokenizer tokenizer/morigo_tiny_64m/tokenizer.json `
  --device cuda `
  --temperature 0.7 `
  --top-k 40 `
  --top-p 0.9
```

The maximum number of newly generated tokens is
`min(max_new_tokens, max_seq_len - prompt_len)`. Use `/clear` to reset the
conversation and `exit` to stop.

## Data Formats

Pretraining JSONL uses one document per line. Plain `.txt` files are also
supported; separate documents with a blank line or `<|endoftext|>`.

```json
{"text":"A language model learns to predict the next token."}
```

SFT JSONL uses a `conversations` or `messages` array:

```json
{"conversations":[{"role":"system","content":"You are a concise assistant."},{"role":"user","content":"What is tokenization?"},{"role":"assistant","content":"Tokenization converts text into token IDs."}]}
```

Supported roles are `system`, `user`, and `assistant`. System messages are
optional. Padding and prompt tokens are excluded from the SFT loss, and samples
with no assistant target after truncation are skipped.

`train_sft.py` accepts one SFT file. Combine compatible records into one JSONL
file before training, or fine-tune in separate stages.

## Checkpoints

| Artifact | Description |
| --- | --- |
| `step_*.pt` | Full resumable checkpoint saved every `--save-interval` steps |
| `latest.pt` | Full checkpoint saved at epoch completion or a normally completed `--max-steps` run |
| `lora.pt` | Adapter-only file containing LoRA tensors and metadata |
| `merged.pt` | Inference checkpoint with LoRA folded into the base weights |

Full checkpoints contain model weights, AdamW and scaler state, config, epoch,
global step, and tokenizer path. AdamW stores two extra tensors per trainable
parameter, which is why these files are large. `step_0000100.pt` means 100
optimizer updates; one update uses `batch_size x grad_accum` samples.

`latest.pt` is written after an epoch or a normally completed `--max-steps` run.
It is not written automatically after `Ctrl+C`. Use an existing `step_*.pt`
with `--resume` instead.

LoRA SFT freezes the base model and trains only new adapters. Its `latest.pt`
contains the base model plus adapters, but AdamW only tracks adapter parameters,
so it is usually smaller than a pretrained `latest.pt`. `lora.pt` cannot be
loaded alone by `chat.py`. `merged.pt` is created from the SFT `latest.pt` by
folding LoRA into the base weights; it contains no optimizer or scaler state.
Full-parameter SFT (`--lora-rank 0`) writes `step_*.pt` and `latest.pt`, but not
`lora.pt` or `merged.pt`.

## Common Issues

| Problem | Check |
| --- | --- |
| CUDA is unavailable | Install the PyTorch wheel matching the installed GPU and driver |
| Prepared data is inconsistent | Rerun `prepare_pretrain.py` with `--overwrite` |
| Tokenizer vocabulary mismatch | Use the same tokenizer for preparation, training, and inference |
| Tokenizer crashes at `Count pairs` with `memory allocation ... failed` | Too many documents for RAM; lower `--max-documents` (for example, `500000`) |
| MiniMind SFT has unsupported roles or tool/reasoning fields | Run `clean_minimind_sft.py` before `train_sft.py` |
| 8 GB GPU runs out of memory for 64M training | Use `--batch-size 2`, double `--grad-accum`, and keep `--grad-checkpointing` enabled |
| No `latest.pt` after `Ctrl+C` | Resume from the latest `step_*.pt` or use a smaller save interval |
| Chat output is noisy or repetitive | Train on more and better data, then tune temperature and sampling |
