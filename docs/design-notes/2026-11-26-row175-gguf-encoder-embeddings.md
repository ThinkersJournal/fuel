# Row 173 (provisional; first drafted as 175, the file name keeps that): GGUF encoder embeddings (design note)

Status: DESIGN, nothing built. Opened 2026-11-26. Owner: Fuel 1. Consumer: Lightbulb `/v1/embeddings` (CireSnave board 505: "Yes for the embeddings endpoint."). Scheduled, not a skip (6.21). The row number is provisional; the PM renumbers at the gate.

## Facts at origin/main dcf8c46a (read by `git show`, 2026-11-26)
- Encoder models exist in `fuel-transformers/src/models/`: `lazy_bert`, `lazy_distilbert`, `lazy_jina_bert`, `lazy_nomic_bert`, `lazy_modernbert`, `lazy_debertav2`, `lazy_xlm_roberta`, `lazy_stella_v5`, `lazy_nvembed_v2`.
- Every `forward` takes ONE sequence (`&[u32]`, batch 1). `lazy_bert::forward` documents "Assumes all tokens are valid (no padding / mask)". `nomic_bert`, `jina_bert`, `modernbert` take an optional additive `attention_mask` Tensor; `stella_v5::forward_with_mask` and `nvembed_v2::forward` take `&[u32]` masks.
- Weights: safetensors via `MmapedSafetensors::load_from_mmapped` (read for bert, jina_bert, modernbert).
- GGUF: 0 hits for "gguf" in the encoder model files; the same search finds it in `lazy_quantized_qwen2.rs` (positive control). No GGUF encoder path.
- Pooling: per-model code (mean in stella/nvembed/bert example, last-token in the gte-qwen example); `Tensor::l2_normalize` in `fuel-tensor/src/lazy.rs`. No shared API.

## Goal
One shared embedding API that loads the GGUF encoders Ollama users run and returns L2-normalised vectors for padded batches, with reference vectors proving agreement.

## UNVERIFIED (from memory of llama.cpp conventions; slice 0 reads real GGUF headers and cites each key)
- Architecture strings: bert-family (all-minilm, bge-large, mxbai-embed-large, snowflake-arctic-embed) `bert`; nomic-embed-text `nomic-bert`; bge-m3 an XLM-RoBERTa checkpoint, probably `bert` with a different tokenizer model. Keys expected: `<arch>.pooling_type` (none/mean/cls/last), `<arch>.attention.causal`, `<arch>.embedding_length`, `<arch>.block_count`, `<arch>.attention.layer_norm_epsilon`, `<arch>.context_length`, `tokenizer.ggml.model`.
- Slice 0 deliverable: a table (family, file, sha256, arch string, pooling_type, causal, tokenizer model) read with Fuel's own GGUF reader, plus the origin and licence of each file used.

## Slice 0, partial: two real GGUF headers read (2026-11-26)
Source: llama.cpp `models/ggml-vocab-*.gguf` fixtures in the box's GGUF corpus (`C:\models\gguf-corpus/llamacpp-vocab/`, listed with sha256 in its `MANIFEST.json`; llama.cpp is MIT). They are VOCAB-ONLY (0 tensors): they carry metadata, not weights. Read with a throwaway GGUF v3 key reader (`/c/cb/ggufmeta.py`, not in the repo).
- `ggml-vocab-bert-bge.gguf` (sha256 `fbcbe222...54a854`, 627,549 bytes): `general.architecture = bert`; `bert.block_count 12`, `bert.context_length 512`, `bert.embedding_length 384`, `bert.feed_forward_length 1536`, `bert.attention.head_count 12`, `bert.attention.layer_norm_epsilon 1e-12`, `bert.attention.causal = False`, `tokenizer.ggml.model = bert`, `tokenizer.ggml.pre = bert-bge`, `cls_token_id 101`, `seperator_token_id 102` (llama.cpp's spelling), `padding_token_id 0`, `token_type_count 2`. NO `bert.pooling_type` key in this fixture: a real bge/MiniLM GGUF must be read to learn whether the converter writes it (UNVERIFIED for weights files).
- `ggml-vocab-nomic-bert-moe.gguf` (sha256 `90a67469...fe5f9`, 6,821,877 bytes): `general.architecture = nomic-bert-moe` (the MoE variant, not v1/v1.5 `nomic-bert`), `nomic-bert-moe.pooling_type = 1` (mean), `.attention.causal = False`, `.rope.freq_base 10000`, `.moe_every_n_layers 2`, `.expert_count 8`, `.expert_used_count 2`, `tokenizer.ggml.model = t5` (a SentencePiece unigram tokenizer, 250,048 tokens).
- Established: the bert family uses arch string `bert` with `<arch>.attention.causal = false`; `<arch>.pooling_type` exists as a key (1 = mean in this file). NOT established: the arch strings of nomic-embed-text v1/v1.5, mxbai, all-minilm, bge-m3, arctic (no file of those on the box); the pooling_type encoding for cls/last (assumed 2/3 from llama.cpp, unread); tensor names (no weights read). Slice 0 stays open until a real weights GGUF per family is read.

## Design
1. `EmbeddingModel` trait in a new module (location decided with Lightbulb's note): `embed(&self, batch: &[Vec<u32>]) -> Result<Tensor /* [B, hidden], L2-normalised */>`, `pooling() -> Pooling { Mean, Cls, LastToken }`, `hidden_size()`. Pooling comes from GGUF `pooling_type` (or the safetensors config), never hard-coded per call.
2. Padding: right-pad to the batch max, build a `[B, 1, 1, S]` additive mask (0 / -inf as a select, not an additive band: see PIP #715 M1), bidirectional attention (no causal mask). Mean pooling divides by the mask sum; CLS takes position 0; last-token takes the last unmasked position. A fully-masked row is a typed Err, not a NaN.
3. Encoders get a `batch` dimension: today's batch-1 forwards become the `B=1` case of the new path; the old signatures stay until callers move.
4. GGUF encoder loader: maps GGUF tensor names to the existing weight structs, reusing the quantized-matmul path for quantized files.

## Correctness gate
Per family, reference vectors from llama.cpp (`llama-embedding`) and sentence-transformers on a fixed 8-sentence corpus including a padded-length mix, recorded with tool version, model file sha256 and licence. Pass = cosine >= tolerance calibrated by sabotage (not inherited), f32 and f16, CPU first, then CUDA, then Vulkan. A batch of N padded sequences must equal N singleton runs within that tolerance (the padding-invariance control).

## Lightbulb requirements (their finding 2026-11-26, read from their message, not their note)
- Token ids only; Lightbulb tokenizes, counts usage and rejects over-length input (never truncates). Ids INCLUDE the model's special tokens (CLS/SEP); the mask covers them.
- `max_position()` exposed beside `hidden_size()`.
- `normalized()` flag from config, not hard-coded L2 (some models want raw vectors).
- Matryoshka: nomic-embed-text-v1.5 applies layer_norm over the full width BEFORE truncating, then L2; truncate-then-renorm is wrong for it and fine for mxbai. Expose an optional `layer_norm + truncate(dim) + L2` step (or the pre-L2 pooled vector), selected by model config.
- Call shape: one request array at a time, B <= 64. First model: nomic-embed-text (nomic_bert) or bge/MiniLM, whichever lands first; slice 1 stays bert-family MiniLM/bge, nomic-bert is slice 3 unless Lightbulb asks to swap.

## Slices
0. GGUF header table (above) + gaps/ROADMAP citation. 1. ONE family end to end: bert-family MiniLM/bge on CPU f32 (smallest): loader, mask, pooling, normalise, reference vectors. 2. f16, then CUDA/Vulkan. 3. nomic-bert, then xlm-roberta (bge-m3), then arctic. 4. Lightbulb integration; `release_pooled_memory` for encoders when it lands (Lightbulb's ask, not built).


## Slice 0, weights headers read (2026-12-02)
Three real GGUF files, first 4,000,000 bytes each (header, metadata and tensor-info table are complete; tensor data is not), read with a throwaway reader (`/c/cb/ggufmeta.py`, `/c/cb/gguft.py`, not in the repo). Origin: Hugging Face Hub GGUF conversions of bge-small-en-v1.5, all-MiniLM-L6-v2 and nomic-embed-text-v1.5 (licences to be recorded with the sha256 before any file is used as a fixture; not yet done).
- bge-small-en-v1.5 (f16, `general.file_type 1`): arch `bert`, 197 tensors, 12 blocks, width 384, ffn 1536, 12 heads, eps 1e-12, `bert.pooling_type = 2` (CLS), causal false, tokenizer model `bert`, vocab 30522, context 512.
- all-MiniLM-L6-v2 (`file_type 2`, Q4_0): arch `bert`, 101 tensors, 6 blocks, width 384, `bert.pooling_type = 1` (mean).
- nomic-embed-text-v1.5 (`file_type 2`): arch `nomic-bert`, 112 tensors, 12 blocks, width 768, ffn 3072, `nomic-bert.pooling_type = 1` (mean), `rope.freq_base 1000`, context 2048; NO position table, fused `attn_qkv`, gated `ffn_gate`/`ffn_up`/`ffn_down`.
- Pooling encoding now read: 1 = mean, 2 = CLS (3 = last still unread).
- Tensor names, bert: `token_embd.weight`, `position_embd.weight`, `token_types.weight`, `token_embd_norm.{weight,bias}`; per block `blk.N.attn_{q,k,v}.{weight,bias}`, `attn_output.{weight,bias}`, `attn_output_norm.{weight,bias}`, `ffn_up.{weight,bias}`, `ffn_down.{weight,bias}`, `layer_output_norm.{weight,bias}`. Weights f16 (type 1) or quantised, biases and norms f32 (type 0). Post-LN BERT: the `*_norm` after attention and after the FFN.
- Established: a bert-arch loader needs no fused qkv and takes pooling from the key; nomic-bert (slice 3) differs in fused qkv, gated FFN, no position table, RoPE.


## Slice 1, measured (2026-12-02, CPU f32, bge-small-en-v1.5 f16)
`BertGguf` (fuel-transformers `lazy_bert`) against Ollama 0.40.17 on the same GGUF blob (sha256 `f0b2fef971e8...9bae999`), 32 sentences (up to 36 tokens, one sequence at a time): cos min 0.9999991, max element gap 4.6e-4, the reference repeats itself exactly. Sabotages: mean for CLS cos 0.930..0.967; first token dropped 0.637..0.995; last-token for CLS is NOT discriminating (this model's [CLS] and [SEP] states coincide). Test `bert_gguf_parity.rs` (6 of the cases as a fixture, threshold 0.9999). Padded batches (`embed_batch`, right padding, -inf select at padded keys) added the same day: the 6 fixture cases in one batch pass the same threshold, and a unit test holds batch == single rows. NOT done: f16 weights kept as f16, CUDA/Vulkan, other families, `Architecture::Bert` in the loaders enum.

## Slice 3, measured (2026-12-04, CPU f32, nomic-embed-text-v1.5 f16)
`NomicBertGguf` (fuel-transformers `lazy_nomic_bert`) against Ollama 0.40.17 on the same GGUF blob (sha256 `f7af6f66...1c2fdb`, `nomic-ai/nomic-embed-text-v1.5-GGUF`, Apache-2.0), 6 sentences (4 to 36 tokens): cos min 0.999996. Sabotages: CLS for mean 0.880..0.972; first token dropped 0.858..0.975; interleaved for split-half RoPE 0.855..0.955. Read from the match: `ffn_up` is the value path, `ffn_gate` the SiLU gate, RoPE is split-half. Padded batches (`embed_batch`, right padding, -inf select at padded keys) added the same day: the 6 fixture cases in one batch pass the 0.9999 threshold (lowest 0.999996), and a unit test holds batch == single rows (with the mask removed it fails, max abs 0.0074). Matryoshka is `matryoshka_layer_norm_truncate` (formula oracle only, no reference-engine vectors). `Architecture::NomicBert` added the same day. The GGUF headers read name no normalise setting, so `normalize` is a caller setting on `BertGguf` and `NomicBertGguf` (default `true`, reported by `EmbeddingModel::normalized`). NOT done: f16 weights kept as f16, CUDA/Vulkan.


## Second bert file, measured (2026-12-08, CPU f32, all-MiniLM-L6-v2 F16)
Ollama's `all-minilm:latest` (blob sha256 `797b70c4...be4662`, Apache-2.0): arch `bert`, 6 blocks, width 384, `pooling_type = 1` (mean), vocabulary identical to bge-small's. `BertGguf` loads it with no code change. Against Ollama on the same blob (CPU), 6 sentences, single and padded: lowest cosine 0.999999. Sabotages: CLS for mean at most 0.649; first token dropped at most 0.976. Test `bert_gguf_parity.rs`. NOT done: CUDA/Vulkan, bge-m3, arctic.

## Third bert file, measured (2026-12-08, CPU f32, mxbai-embed-large-v1 F16)
Ollama's `mxbai-embed-large:latest` (blob sha256 `819c2adf...e39c3d`, Apache-2.0): arch `bert`, 24 blocks, width 1024, `pooling_type = 2` (CLS), vocabulary identical to all-MiniLM's. `BertGguf` loads it with no code change. Against Ollama on the same blob (CPU), 6 sentences, single and padded: lowest cosine 0.999999. Sabotages: mean for CLS at most 0.9735; first token dropped at most 0.9901.

## Fourth bert file, measured (2026-12-08, CPU f32, bge-large-en-v1.5 F16)
Ollama's `bge-large:latest` (blob sha256 `92b37e50...d411df`, MIT): arch `bert`, 24 blocks, width 1024, `pooling_type = 2` (CLS), same vocabulary. Loads with no code change. Same 6 sentences, single and padded: lowest cosine 0.999999. Sabotages: mean for CLS at most 0.9789; first token dropped at most 0.9892.

— lane: fuel

## Fifth bert file, measured (2026-12-08, CPU f32, snowflake-arctic-embed-l F16)
Ollama's `snowflake-arctic-embed:latest` (blob sha256 `fb3b66c7...ec5`, Apache-2.0): arch `bert`, 24 blocks, width 1024, `pooling_type = 2` (CLS), vocabulary identical to mxbai's. Loads with no code change. Same 6 sentences, single and padded: lowest cosine 0.999999. Sabotages: mean for CLS at most 0.9966; first token dropped at most 0.9883. The reference vectors are for the text as given, with no query prefix.

## bge-m3, measured (2026-12-08, CPU f32, bge-m3 F16)
Ollama's `bge-m3:latest` (blob sha256 `daec91ff...3062c`, MIT): an XLM-RoBERTa checkpoint under arch `bert`, 24 blocks, width 1024, 8192 positions, `pooling_type = 2` (CLS), tokenizer model `t5` (250,002 entries). One token type, declared by `tokenizer.ggml.token_type_count = 1`; the loader now reads that key (it assumed 2 and refused the file). Same 6 sentences, single and padded, ids from `BAAI/bge-m3` `tokenizer.json`: lowest cosine 0.999999. Sabotages: mean for CLS at most 0.8825; first token dropped at most 0.9892. NOT done: CUDA/Vulkan.

## CUDA and Vulkan, measured (2026-12-08, all-MiniLM-L6-v2 F16 and nomic-embed-text-v1.5 F16)
`bert_gguf_device_live.rs` builds the graph with the model's `forward_batch` (one padded batch, the 6 reference cases) and realizes it with each device; pooling is applied in the test. Lowest cosine on both devices: all-MiniLM 0.9999994, nomic 0.999996. MatMul launches: all-MiniLM 48 on the device; nomic 84 on Vulkan, 72 on CUDA and 12 on the CPU. LayerNormLastDim runs on the CPU everywhere, and nomic's Rope runs on the CPU with a CUDA device (GAP-424). Weights are the default F32 load. NOT done: other files, F16-kept weights, and a device argument on `embed`.
