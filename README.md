# poetry-gen

API untuk generate puisi bahasa Indonesia. Model seq2seq dengan Bahdanau attention, di-serve pakai FastAPI.

## Cara kerja

1. Input: beberapa baris awal puisi (prompt)
2. Teks di-tokenize pakai SentencePiece (vocab 1000 token)
3. Encoder memproses prompt, decoder generate kelanjutan puisi
4. Decoding pakai beam search (default width=3), bisa juga greedy

Model dilatih dari dataset [puisi-indonesia](https://www.kaggle.com/datasets/ilhamfp31/puisi-indonesia) — ~7190 puisi, di-split jadi ~14k pasang prompt-continuation.

## Setup

```bash
pip install fastapi uvicorn tensorflow numpy sentencepiece
```

Pastikan folder `artifacts_poetry/` ada dan isinya lengkap:

- `best_seq2seq_attention_puisi.keras` — model weights
- `spm_poetry.model` — SentencePiece tokenizer
- `training_config.json` — konfigurasi model & decoding

## Jalankan

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

## API

### `GET /`

Health check.

### `POST /generate`

```json
{
  "prompt": "di bawah langit malam",
  "mode": "beam"
}
```

- `prompt` — baris awal puisi
- `mode` — `"beam"` (default) atau `"greedy"`

Response:

```json
{
  "prompt": "di bawah langit malam",
  "mode": "beam",
  "generated_text": "..."
}
```

## Detail model

| Parameter | Nilai |
|---|---|
| Arsitektur | Seq2seq + Bahdanau attention |
| Embedding dim | 128 |
| Encoder units | 128 |
| Decoder units | 256 |
| Max input length | 14 token |
| Max output length | 96 token |
| Dropout | 0.2 |
| Tokenizer | SentencePiece (unigram, 1000 vocab) |
