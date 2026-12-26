"""Fit and persist the ResearchHub TF-IDF and collaborative models."""
from pathlib import Path
import time
from researchhub import ROOT, Recommender, load_dataset

start=time.perf_counter()
papers,ratings=load_dataset()
model=Recommender(papers,ratings)
path=ROOT/'researchhub_model.joblib'
model.save(path)
print(f"Saved trained model: {path}")
print(f"Papers: {model.n:,}; users: {model.n_users:,}; valid interactions: {len(ratings):,}")
print(f"TF-IDF vocabulary: {len(model.vectorizer.vocabulary_):,} terms")
print(f"Training time: {time.perf_counter()-start:.1f}s")
for method in ('content','collaborative','hybrid'):
    recs=model.recommend(user=0,method=method,k=10)
    print(f"{method}: {len(recs)} recommendations; first = {recs[0]['title'] if recs else 'none'}")
