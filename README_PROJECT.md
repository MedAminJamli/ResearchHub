# ResearchHub

Runnable personalized research paper recommender for CiteULike-a, with content-based, collaborative and hybrid algorithms, human-readable reasons, discovery mode, catalog search and evaluation.

## Run the React application

```powershell
python -m pip install -r requirements.txt
python train_model.py
npm --prefix frontend install
# Terminal 1
python -m uvicorn api:app --reload
# Terminal 2
npm --prefix frontend run dev
```

Open http://127.0.0.1:5173. The React client uses the FastAPI backend on port 8000. `train_model.py` fits TF-IDF vocabulary and paper vectors over the full catalog, builds normalized user-item vectors from valid bookmarks, and saves `researchhub_model.joblib`. The API loads this trained artifact. The artifact and account database are local generated files; retrain after changing data or model settings.

## Accounts, confirmation, and OAuth setup

Copy `.env.example` to `.env`, set a random `SESSION_SECRET`, and configure SMTP plus OAuth credentials before using account registration or provider sign-in. Email/password registration sends a one-time confirmation link that expires after 30 minutes; login is denied until the link is followed. Confirmation mail uses authenticated SMTP (Gmail SMTP with an app password or Microsoft 365 SMTP AUTH). Google and Microsoft sign-in use OpenID Connect through Authlib; first provider sign-in creates a verified account, and later sign-ins map to the same account by email.

Register OAuth web applications with these callback URLs:

- Google: `http://127.0.0.1:8000/api/auth/google/callback`
- Microsoft Entra ID: `http://127.0.0.1:8000/api/auth/microsoft/callback`

Put the client IDs and secrets in `.env` as shown in `.env.example`. Microsoft app registration must allow the account types you want (the default tenant setting is `common`). For deployed environments, use HTTPS redirect URIs and set `FRONTEND_URL` and provider callback URLs to the deployed host. Never commit `.env` or expose OAuth client secrets in React.

The previous Streamlit prototype remains available with `python -m streamlit run app.py`.

The app reads `raw-data.csv`, `users.dat`, `tags.dat`, and `item-tag.dat` from this folder. No service/API is needed.

## Data and preprocessing

`raw-data.csv` contains `doc.id`, normalized `title`, CiteULike ID, `raw.title`, and `raw.abstract`. Each line of `users.dat` starts with a count followed by zero-based paper indices. `item-tag.dat` contains per-paper tag indices into `tags.dat`. The loader joins tags to title and abstract text; empty text is tolerated. TF-IDF lowercases, removes English stop words, uses unigrams and bigrams, and ignores terms found in fewer than two papers. The metadata has no author or publication date fields, so author filtering and temporal trend analysis cannot be supported.

## Models and evaluation

- Content: cosine similarity of paper TF-IDF vectors to the mean vector of the researcher's selected papers.
- Collaborative: user bookmark-vector cosine similarity; neighboring users' bookmarks score candidates. Without history, popularity is the fallback.
- Hybrid: normalized content and collaborative scores weighted 0.55 and 0.45.
- Discovery: blends the selected model with profile distance and inverse popularity to widen exploration.
- All recommenders exclude selected papers; explanations identify shared terms or collaborative/popularity evidence.

Evaluation holds out one bookmark per user with at least three interactions, then compares models at K=10 using precision, recall, NDCG and MRR. It also reports catalog coverage and mean response time. The app calculates results on demand; no results are fabricated. This is a per-user random split because timestamps are absent. One held-out positive per user makes the metrics conservative. Throughput, memory and scalability need separate load tests before being claimed.

## References

Dataset: CiteULike-a, described in the repository README. Algorithm context: Wang, Chen, and Li, “Collaborative Topic Regression with Social Regularization for Tag Recommendation,” IJCAI 2013. Text features use scikit-learn TF-IDF; neighbor scores use cosine similarity and SciPy sparse matrices. The project does not call external recommendation APIs.
