from fastapi import FastAPI
from pydantic import BaseModel
import json
import numpy as np
import tensorflow as tf
import sentencepiece as spm
from pathlib import Path
import re

app = FastAPI(title="Puisi Generator API")

ARTIFACT_DIR = Path("./artifacts_poetry")
SPM_MODEL_PATH = ARTIFACT_DIR / "spm_poetry.model"
BEST_MODEL_PATH = ARTIFACT_DIR / "best_seq2seq_attention_puisi.keras"
CONFIG_PATH = ARTIFACT_DIR / "training_config.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    cfg = json.load(f)

sp = spm.SentencePieceProcessor()
sp.load(str(SPM_MODEL_PATH))

PAD_ID = cfg["pad_id"]
BOS_ID = cfg["bos_id"]
EOS_ID = cfg["eos_id"]
ENCODER_MAX_LEN = cfg["encoder_max_len"]
DECODER_MAX_LEN = cfg["decoder_max_len"]
BEAM_WIDTH = cfg.get("beam_width", 3)

def normalize_poem(text: str) -> str:
    text = str(text)
    text = text.replace("\\r\\n", "\\n").replace("\\r", "\\n")
    text = text.lower().strip()

    lines = []
    for line in text.split("\\n"):
        line = re.sub(r"\\s+", " ", line).strip()
        if line:
            lines.append(line)

    return "\\n".join(lines)

def to_spm_text(text: str) -> str:
    return normalize_poem(text).replace("\\n", " <newline> ").strip()

def from_spm_text(text: str) -> str:
    text = text.replace("<newline>", "\\n")
    text = re.sub(r"[ \\t]+\\n", "\\n", text)
    text = re.sub(r"\\n[ \\t]+", "\\n", text)
    text = re.sub(r"[ \\t]{2,}", " ", text)
    return text.strip()

def pad_to_len(ids, max_len, pad_id=0):
    ids = ids[:max_len]
    if len(ids) < max_len:
        ids = ids + [pad_id] * (max_len - len(ids))
    return ids

def encode_source_text(text: str):
    ids = sp.encode(to_spm_text(text), out_type=int)
    return pad_to_len(ids, ENCODER_MAX_LEN, PAD_ID)

def decode_ids(ids):
    ids = [int(x) for x in ids if int(x) not in [PAD_ID, BOS_ID, EOS_ID]]
    if len(ids) == 0:
        return ""
    return from_spm_text(sp.decode(ids))

@tf.keras.utils.register_keras_serializable()
class BahdanauAttention(tf.keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.W_query = tf.keras.layers.Dense(units, use_bias=False)
        self.W_value = tf.keras.layers.Dense(units, use_bias=False)
        self.V = tf.keras.layers.Dense(1, use_bias=False)

    def call(self, inputs):
        query, values, value_mask = inputs
        q_proj = self.W_query(query)
        v_proj = self.W_value(values)
        q_proj = tf.expand_dims(q_proj, axis=2)
        v_proj = tf.expand_dims(v_proj, axis=1)
        score = self.V(tf.nn.tanh(q_proj + v_proj))
        score = tf.squeeze(score, axis=-1)

        if value_mask is not None:
            value_mask = tf.cast(value_mask, score.dtype)
            value_mask = tf.expand_dims(value_mask, axis=1)
            score = score + (1.0 - value_mask) * (-1e9)

        attention_weights = tf.nn.softmax(score, axis=-1)
        context = tf.matmul(attention_weights, values)
        return context

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config

model = tf.keras.models.load_model(
    str(BEST_MODEL_PATH),
    custom_objects={"BahdanauAttention": BahdanauAttention},
    safe_mode=False
)

def beam_search_generate(model, prompt, beam_width=3, max_steps=None):
    prompt = normalize_poem(prompt)
    enc_ids = np.asarray([encode_source_text(prompt)], dtype=np.int32)

    max_steps = max_steps or DECODER_MAX_LEN
    beams = [([BOS_ID], 0.0)]
    completed = []

    for _ in range(max_steps - 1):
        all_candidates = []

        for seq, score in beams:
            if seq[-1] == EOS_ID:
                completed.append((seq, score))
                continue

            dec_ids = np.asarray([pad_to_len(seq, DECODER_MAX_LEN, PAD_ID)], dtype=np.int32)
            logits = model.predict([enc_ids, dec_ids], verbose=0)[0, len(seq) - 1, :]
            log_probs = tf.nn.log_softmax(logits).numpy()

            top_ids = np.argsort(log_probs)[-beam_width:][::-1]
            for token_id in top_ids:
                token_id = int(token_id)
                if token_id == PAD_ID:
                    continue
                all_candidates.append((seq + [token_id], score + float(log_probs[token_id])))

        if not all_candidates:
            break

        all_candidates = sorted(all_candidates, key=lambda x: x[1] / ((len(x[0]) + 1) ** 0.7), reverse=True)
        beams = all_candidates[:beam_width]

    final_candidates = completed + beams
    final_candidates = sorted(final_candidates, key=lambda x: x[1] / ((len(x[0]) + 1) ** 0.7), reverse=True)
    best_seq = final_candidates[0][0]

    if EOS_ID in best_seq:
        eos_index = best_seq.index(EOS_ID)
        best_seq = best_seq[:eos_index]

    return decode_ids(best_seq[1:])

class GenerateRequest(BaseModel):
    prompt: str
    mode: str = "beam"

@app.get("/")
def root():
    return {"status": "ok", "message": "Puisi Generator API"}

@app.post("/generate")
def generate(req: GenerateRequest):
    if req.mode == "greedy":
        text = beam_search_generate(model, req.prompt, beam_width=1)
    else:
        text = beam_search_generate(model, req.prompt, beam_width=BEAM_WIDTH)

    return {
        "prompt": req.prompt,
        "mode": req.mode,
        "generated_text": text
    }
