# Unsupervised Learning CAT – Deployed Models

**RP Kigali College – ICT Department**
Armand Ikirezi (26RP01866) · Mariam Nyirarukundo (26RP01395)

A Streamlit web app that deploys the two clustering models from the CAT:

| Page | Model | What it does |
|---|---|---|
| Q1 – Isoko customers | K-Means (k = 4) on 7 standardised features | Assigns a customer to one of 4 segments and recommends a promotion |
| Q2 – Maize farms | K-Means (k = 3) on 6 standardised features (log farm size) | Assigns a farm to one of 3 segments and recommends extension advice |

Each page can predict **one record** (form), **segment a whole CSV file** (upload/download), and **show the segment profiles** with a PCA chart.

## Files
| File | Purpose |
|---|---|
| `streamlit_app.py` | The web app |
| `isoko_segment_model.joblib`, `maize_segment_model.joblib` | Saved models (scaler + K-Means + PCA) exported from the notebooks |
| `isoko_customers.csv`, `rwanda_maize_yield_simulated.csv` | Training data. If a saved model cannot be loaded (different scikit-learn version), the app retrains it from these with the notebook's exact steps |
| `Q1_…ipynb`, `Q2_…ipynb` | The analysis notebooks |
| `requirements.txt` | Python packages (versions pinned to match the saved models) |
| `render.yaml` | Render Blueprint: build/start commands and health check |
| `.python-version` | Python version used on Render (3.13) |
| `.streamlit/config.toml` | Streamlit server settings for hosting |

## Run locally
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Render
1. Push this folder to a GitHub repository (all files, including the hidden `.streamlit/` folder and `.python-version`).
2. On Render: **New → Blueprint**, pick the repository and click **Apply**. Render reads `render.yaml` and creates the service.
   *Or* **New → Web Service**, pick the repository and set:
   * Runtime: **Python 3**
   * Build command: `pip install -r requirements.txt`
   * Start command: `streamlit run streamlit_app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
   * Instance type: **Free**
3. Wait for the build (about 3–5 minutes). The app opens at `https://ml-cat-streamlit.onrender.com` (or the name you chose).

On the free plan the app sleeps after 15 minutes without visitors; the first visit after that takes about a minute to wake it up.
