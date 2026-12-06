# Urdu Podcast Emotion Analyser (Streamlit)

Upload a transcribed podcast episode CSV (`start_s`, `transcript`) → predicted emotion per clip (12 classes), a 5-minute
emotion-trend graph, a per-clip timeline, and a downloadable predictions CSV. Runs on a free CPU.

## Contents (code + trained weights only — no project data)
```
app.py              Streamlit app
requirements.txt    CPU-only dependencies
model/config.json   encoder name, pooling, class list, CV scores (written by the notebook)
model/classifier.pt trained MLP weights + feature scaler (written by the notebook)
```
The multilingual text encoder (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` or `xlm-roberta-base`,
as recorded in `config.json`) is downloaded from Hugging Face on first start and cached.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud (public link)
1. Create a **new GitHub repo** and push only this `app/` folder (the `.gitignore` blocks CSV/MP3 files).
2. Go to share.streamlit.io → *Create app* → pick the repo, branch `main`, main file `app.py`, Python 3.11.
3. Deploy. The first load downloads the encoder (~0.5 GB for MiniLM); later runs are cached.

Alternative: run the optional *Colab tunnel* cell at the end of the notebook.

## Test
Use `app_test_episode.csv` produced by the notebook (an episode held out from the exported model's training).
Do **not** commit it to the repo.
