# ReviewIQ — Product Reviews Categorization & Sentiment Analysis
My project is on: Product Reviews Categorization and Sentiment Analysis
A single Streamlit app that implements all 5 capstone modules(given below) with a pastel, glass-morphic, 3D-accented UI.
<br>(Tip: While running in streamlit make sure you have light theme mode on in streamlit,as "the colour of the text" is set according to light device theme)<br>

## Modules
1. **Dynamic Category Taxonomy & Multi-Label Classification** — TF-IDF + One-vs-Rest Logistic Regression, weak-labelled via a keyword taxonomy (8 categories, easily extendable).
2. **Aspect-Based Sentiment Analysis (ABSA)** — sentence-level aspect extraction (10 aspects) + VADER sentiment, visualized as stacked bars + heatmap.
3. **Fake / Anomalous Review Detection** — 4 heuristics: review velocity, sentiment-rating mismatch, near-duplicate text (TF-IDF cosine similarity), generic extreme-rating spam.
4. **Smart Summarization** — extractive TextRank (TF-IDF + PageRank) producing Top Pros / Top Cons / Urgent Fixes per product.
5. **Real-Time Alerting** — rule engine (verified purchase + critical category + low positivity) that auto-drafts a customer support email.

Plus a **Live Review Analyzer** tab to run the whole pipeline on any typed-in review.

## Run it in VS Code
1. Open a terminal (`` Ctrl+` ``) and create/activate a virtual environment (optional but recommended):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate      # Windows
   source .venv/bin/activate   # macOS/Linux
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```
   Or press `F5` — a "Streamlit: Run app.py" debug config is already included in `.vscode/launch.json`.
4. It opens automatically at `http://localhost:8501`.

## Deploy on Streamlit Community Cloud
1. Push this whole folder to a GitHub repo (the `.gitignore` already excludes caches/venv).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Point it at your repo, branch, and set **Main file path** to `app.py`.
4. Deploy — `requirements.txt` and `.streamlit/config.toml` (theme) are picked up automatically.

## Data
- Ships with a synthetic 220-review demo dataset (5 products, including an injected "review-bombing" burst so the fake-review detector has something to catch).
- Or upload your own CSV via the sidebar with columns:
  `review_id, user_id, product_id, product_name, rating, review_text, verified_purchase, review_date`


