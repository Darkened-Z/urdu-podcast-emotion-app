"""Urdu podcast emotion analyser — Streamlit app (Task 5).

Upload a transcribed episode CSV (columns: start_s, transcript) -> per-clip emotion, 5-minute trend graph,
per-clip timeline, downloadable predictions. Runs on CPU; the encoder and classifier are loaded once (cached).
"""
import io
import json
import os
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

MODEL_DIR = Path(__file__).parent / "model"
REQUIRED = ["start_s", "transcript"]
EMO_COLORS = {"neutral": "#9e9e9e", "happy": "#f2b701", "sad": "#3969ac", "anger": "#e73f74", "fear": "#7f3c8d",
              "surprise": "#11a579", "disgust": "#80ba5a", "contempt": "#008695", "sarcastic": "#cf1c90",
              "excited": "#f97b72", "sympathetic": "#4b4b8f", "hopeful": "#a5aa99"}

st.set_page_config(page_title="Urdu Podcast Emotion Analyser", layout="wide")
torch.set_num_threads(max(1, torch.get_num_threads()))


class MLP(nn.Module):
    """Must match the classifier trained in the notebook."""
    def __init__(self, d_in, n_out, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net(x)


def collapse_loops(text, max_n=8):
    """Collapse Whisper repetition loops (same preprocessing as in training)."""
    toks = str(text).split()
    out, i = [], 0
    while i < len(toks):
        hit = False
        for n in range(1, max_n + 1):
            need = 4 if n == 1 else 3
            if i + n * need > len(toks):
                break
            unit, reps = toks[i:i + n], 1
            while toks[i + reps * n:i + (reps + 1) * n] == unit:
                reps += 1
            if reps >= need:
                out.extend(unit); i += reps * n; hit = True
                break
        if not hit:
            out.append(toks[i]); i += 1
    return " ".join(out)


@st.cache_resource(show_spinner="Loading model (first run downloads the text encoder)…")
def load_model():
    cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(cfg["encoder"])
    enc = AutoModel.from_pretrained(cfg["encoder"]).eval()
    ck = torch.load(MODEL_DIR / "classifier.pt", map_location="cpu")
    clf = MLP(cfg["input_dim"], len(cfg["classes"]), cfg["hidden"], cfg["dropout"])
    clf.load_state_dict(ck["state_dict"]); clf.eval()
    return cfg, tok, enc, clf, ck["mu"].float(), ck["sd"].float(), ck["present"].bool()


@torch.no_grad()
def predict(texts, cfg, tok, enc, clf, mu, sd, present, progress, bs=16):
    n = len(texts)
    probs = np.zeros((n, len(cfg["classes"])), np.float32)
    order = np.argsort([len(t) for t in texts])
    for i in range(0, n, bs):
        idx = order[i:i + bs]
        batch = tok([texts[j] if texts[j].strip() else " " for j in idx], padding=True, truncation=True,
                    max_length=cfg["max_len"], return_tensors="pt")
        h = enc(**batch).last_hidden_state
        if cfg["pooling"] == "cls":
            emb = h[:, 0]
        else:
            m = batch["attention_mask"].unsqueeze(-1).float()
            emb = (h * m).sum(1) / m.sum(1).clamp(min=1)
        logits = clf((emb - mu) / sd)
        logits[:, ~present] = -1e9
        probs[idx] = F.softmax(logits, -1).numpy()
        progress.progress(min(1.0, (i + len(idx)) / n), text=f"Classifying clips {min(i + bs, n)}/{n}")
    return probs


st.title("🎙️ Urdu Podcast Emotion Analyser")
st.caption("Upload a transcribed podcast episode (CSV with `start_s` and `transcript`, like the project CSVs). "
           "Each clip gets one of 12 emotions; trends are shown in 5-minute bins.")

if not (MODEL_DIR / "config.json").exists():
    st.error("Model files not found in `app/model/`. Run the notebook's export cell and copy "
             "`config.json` and `classifier.pt` into `app/model/`.")
    st.stop()

cfg, tok, enc, clf, mu, sd, present = load_model()
with st.sidebar:
    st.subheader("Model")
    st.write(f"**Encoder:** `{cfg['encoder']}` ({cfg['pooling']} pooling)")
    st.write(f"**Classifier:** MLP · {cfg.get('training', '')}")
    if "cv_macro_f1" in cfg:
        st.write(f"**Held-out-episode CV:** macro-F1 {cfg['cv_macro_f1']:.3f} · UAR {cfg['cv_uar']:.3f}")
    st.write(f"**Trained on:** {cfg.get('trained_on', '')}")
    bin_min = st.number_input("Trend bin (minutes)", 1, 30, int(cfg.get("bin_minutes", 5)))

up = st.file_uploader("Episode CSV", type=["csv"])
demo = os.environ.get("APP_DEMO_CSV")          # optional: preload a local file (used for the report screenshot)
if up is None and not (demo and Path(demo).exists()):
    st.info("Waiting for a CSV file…")
    st.stop()

try:
    raw = up.getvalue() if up is not None else Path(demo).read_bytes()
    try:
        df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(raw), encoding="cp1256")
except Exception as e:
    st.error(f"Could not read the file as CSV: {e}")
    st.stop()

df.columns = [str(c).strip() for c in df.columns]
missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    st.error(f"Missing required column(s): **{', '.join(missing)}**. Found columns: {', '.join(df.columns) or '(none)'}. "
             "The CSV needs at least `start_s` (clip start in seconds) and `transcript` (Urdu text).")
    st.stop()
df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
bad = df["start_s"].isna().sum()
if bad == len(df) or len(df) == 0:
    st.error("Column `start_s` has no numeric values (expected clip start time in seconds).")
    st.stop()
if bad:
    st.warning(f"{bad} rows have a non-numeric `start_s` and were dropped.")
    df = df[df["start_s"].notna()]
df = df.sort_values("start_s").reset_index(drop=True)
df["transcript"] = df["transcript"].fillna("").astype(str)
st.success(f"Loaded {len(df)} clips spanning {df.start_s.max() / 60:.1f} minutes.")

t0 = time.time()
bar = st.progress(0.0, text="Starting…")
texts = [collapse_loops(t) if cfg.get("collapse_loops", True) else t for t in df["transcript"]]
P = predict(texts, cfg, tok, enc, clf, mu, sd, present, bar)
bar.progress(1.0, text=f"Done in {time.time() - t0:.1f}s")

classes = cfg["classes"]
out = pd.DataFrame({"clip": np.arange(1, len(df) + 1), "start_s": df.start_s.round(2),
                    "minute": (df.start_s / 60).round(2), "predicted_emotion": np.array(classes)[P.argmax(1)],
                    "confidence": P.max(1).round(3), "transcript": df.transcript})
for c in ["segment_id", "speaker", "end_s"]:
    if c in df.columns:
        out.insert(1, c, df[c])

c1, c2, c3 = st.columns(3)
c1.metric("Clips", len(out))
c2.metric("Non-neutral share", f"{(out.predicted_emotion != 'neutral').mean():.0%}")
top = out.predicted_emotion[out.predicted_emotion != "neutral"].value_counts()
c3.metric("Most frequent emotion (excl. neutral)", top.index[0] if len(top) else "—")

st.subheader("Emotion trends (share of clips per bin)")
out["bin"] = (out.start_s // (bin_min * 60)).astype(int)
ct = pd.crosstab(out["bin"], out["predicted_emotion"])
ct = ct.reindex(range(int(out["bin"].max()) + 1), fill_value=0)          # every bin, every emotion (zeros included)
trend = ct.div(ct.sum(1).replace(0, np.nan), axis=0).fillna(0).stack().rename("share").reset_index()
trend["bin_start_min"] = trend["bin"] * bin_min
order = [c for c in classes if c in set(trend.predicted_emotion)]
color = alt.Color("predicted_emotion:N", title="emotion", sort=order,
                  scale=alt.Scale(domain=order, range=[EMO_COLORS.get(c, "#333") for c in order]))
show_neutral = st.checkbox("Include neutral in the trend graph", value=True)
tr = trend if show_neutral else trend[trend.predicted_emotion != "neutral"]
st.altair_chart(alt.Chart(tr).mark_area(opacity=.85).encode(
    x=alt.X("bin_start_min:Q", title=f"minutes from start ({bin_min}-min bins)"),
    y=alt.Y("share:Q", stack="zero", title="share of clips"), color=color,
    tooltip=["bin_start_min", "predicted_emotion", alt.Tooltip("share:Q", format=".0%")]).properties(height=320),
    use_container_width=True)

st.subheader("Per-clip emotion timeline")
st.altair_chart(alt.Chart(out).mark_circle(size=70).encode(
    x=alt.X("minute:Q", title="minutes from start"),
    y=alt.Y("predicted_emotion:N", sort=classes, title=None), color=color,
    opacity=alt.Opacity("confidence:Q", scale=alt.Scale(domain=[0, 1], range=[0.3, 1]), legend=None),
    tooltip=["clip", "minute", "predicted_emotion", alt.Tooltip("confidence:Q", format=".2f"),
             alt.Tooltip("transcript:N")]).properties(height=360), use_container_width=True)

st.subheader("Predictions")
st.dataframe(out.drop(columns="bin"), use_container_width=True, height=380)
st.download_button("⬇️ Download predictions (CSV)", out.drop(columns="bin").to_csv(index=False).encode("utf-8-sig"),
                   file_name="emotion_predictions.csv", mime="text/csv")
