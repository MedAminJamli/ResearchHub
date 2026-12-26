"""ResearchHub recommendation engine for CiteULike-a."""
from __future__ import annotations
import csv, re, time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import joblib

ROOT = Path(__file__).resolve().parent

def load_dataset(root=ROOT):
    root=Path(root)
    papers=pd.read_csv(root/'raw-data.csv',encoding='latin-1').fillna('')
    # users.dat stores zero-based paper IDs; raw-data.csv doc.id is one-based.
    interactions=[]
    with open(root/'users.dat',encoding='utf-8') as f:
        for uid,line in enumerate(f):
            vals=[int(x) for x in line.split()]
            interactions.extend((uid,p-1) for p in vals[1:] if 1 <= p <= 16980)
    ratings=pd.DataFrame(interactions,columns=['user','item'])
    tags=[]
    with open(root/'tags.dat',encoding='utf-8') as f: tag_names=[x.strip() for x in f]
    with open(root/'item-tag.dat',encoding='utf-8') as f:
        for item,line in enumerate(f):
            vals=[int(x) for x in line.split()]
            tags.append(' '.join(tag_names[t] for t in vals[1:] if 0<=t<len(tag_names)))
    if len(tags)==len(papers): papers['tags']=tags
    else: papers['tags']=''
    papers['text']=(papers['raw.title'].astype(str)+' '+papers['raw.abstract'].astype(str)+' '+papers['tags']).str.lower()
    return papers,ratings

class Recommender:
    def __init__(self,papers,ratings):
        self.papers=papers.reset_index(drop=True); self.ratings=ratings.copy()
        self.n=len(papers); self.n_users=int(ratings.user.max()+1)
        self.vectorizer=TfidfVectorizer(max_features=50000,stop_words='english',ngram_range=(1,2),min_df=2,sublinear_tf=True)
        self.X=self.vectorizer.fit_transform(self.papers.text)
        self.pop=np.asarray(np.bincount(ratings.item,minlength=self.n),float)
        self.pop_norm=self.pop/max(1,self.pop.max())
        self.user_items=[set() for _ in range(self.n_users)]
        for u,i in ratings.itertuples(index=False): self.user_items[int(u)].add(int(i))
        self.item_users=[set() for _ in range(self.n)]
        for u,i in ratings.itertuples(index=False): self.item_users[int(i)].add(int(u))
        self.user_matrix=None
    @classmethod
    def load(cls,path=ROOT/'researchhub_model.joblib'):
        return joblib.load(path)
    def save(self,path=ROOT/'researchhub_model.joblib'):
        # Fit and persist the collaborative user-item representation as part of training.
        self._build_user_matrix()
        joblib.dump(self,path,compress=3)
    def _build_user_matrix(self):
        if self.user_matrix is None:
            from scipy.sparse import csr_matrix
            rows=self.ratings.user.to_numpy(); cols=self.ratings.item.to_numpy()
            self.user_matrix=normalize(csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(self.n_users,self.n)))
    def _content(self,seed):
        if not seed:return np.zeros(self.n)
        profile=normalize(np.asarray(self.X[list(seed)].mean(axis=0)))
        product=self.X@profile.T
        return np.asarray(product.toarray() if hasattr(product,'toarray') else product).ravel()
    def _collab(self,user,seed):
        self._build_user_matrix()
        if user is not None:
            sims=(self.user_matrix@self.user_matrix[int(user)].T).toarray().ravel(); sims[int(user)]=0
            score=np.asarray(self.user_matrix.T@sims).ravel()
        elif seed:
            score=np.zeros(self.n)
            for i in seed:
                us=list(self.item_users[i]);
                if us: score += np.asarray(self.user_matrix[us].sum(axis=0)).ravel()/len(us)
        else: score=self.pop_norm.copy()
        return score
    def recommend(self,user=None,seed=None,method='hybrid',k=10,discovery=False,exclude=None):
        seed=set(seed if seed is not None else (self.user_items[int(user)] if user is not None else []))
        excluded=seed|set(exclude or [])
        c=self._content(seed); cf=self._collab(user,seed)
        c=c/(c.max() or 1); cf=cf/(cf.max() or 1)
        if method=='content': score=c
        elif method=='collaborative': score=cf
        else: score=.55*c+.45*cf
        if discovery:
            # Diversity via an explicit rare-topic and far-from-profile boost.
            score=.65*score+.25*(1-c)+.10/(1+self.pop)
        if excluded: score[list(excluded)]= -1
        inds=np.argsort(-score)[:k]; out=[]
        for i in inds:
            if score[i]<0:continue
            title=str(self.papers.iloc[i]['raw.title'] or self.papers.iloc[i]['title'])
            overlap=Counter(re.findall(r'[a-z]{3,}',self.papers.iloc[i]['text']))
            seed_words=Counter()
            for s in seed: seed_words.update(re.findall(r'[a-z]{3,}',self.papers.iloc[s]['text']))
            shared=[w for w,_ in (overlap&seed_words).most_common(3)]
            why=('Shares terms '+', '.join(shared)+' with your selected papers.' if shared else ('Popular among researchers with similar libraries.' if method!='content' else 'Matches the language in your research profile.'))
            out.append({'item':int(i),'title':title,'abstract':str(self.papers.iloc[i]['raw.abstract']),'score':float(score[i]),'explanation':why,'tags':str(self.papers.iloc[i].get('tags',''))})
        return out

def evaluate(papers,ratings,seed=42):
    rng=np.random.default_rng(seed); groups=ratings.groupby('user').item.apply(list)
    train=[]; tests={}
    for u,items in groups.items():
        if len(items)<3: train.extend((u,i) for i in items); continue
        held=items[int(rng.integers(len(items)))]; tests[int(u)]={int(held)}; train.extend((u,int(i)) for i in items if i!=held)
    tr=pd.DataFrame(train,columns=['user','item']); model=Recommender(papers,tr)
    rows=[]; coverage=set(); lat=[]
    for u,relevant in tests.items():
        start=time.perf_counter(); rec=model.recommend(user=u,k=10); lat.append(time.perf_counter()-start)
        for method in ('content','collaborative','hybrid'):
            rs=model.recommend(user=u,k=10,method=method); ids=[x['item'] for x in rs]; coverage.update(ids)
            hits=[int(i in relevant) for i in ids]; dcg=sum(h/np.log2(j+2) for j,h in enumerate(hits)); idcg=1.0
            rows.append((method,sum(hits)/10,sum(hits),dcg/idcg, next((1/(j+1) for j,h in enumerate(hits) if h),0)))
    df=pd.DataFrame(rows,columns=['model','precision@10','recall@10','ndcg@10','mrr'])
    result=df.groupby('model').mean(numeric_only=True).reset_index(); result['catalog_coverage']=len(coverage)/len(papers); result['mean_latency_ms']=np.mean(lat)*1000
    return result
