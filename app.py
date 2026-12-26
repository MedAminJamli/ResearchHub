import streamlit as st
from researchhub import load_dataset, Recommender, evaluate, ROOT

st.set_page_config(page_title='ResearchHub', page_icon='📚', layout='wide')
@st.cache_resource
def data():
    p, r = load_dataset()
    artifact = ROOT / 'researchhub_model.joblib'
    model = Recommender.load(artifact) if artifact.exists() else Recommender(p, r)
    return p, r, model
p, r, model = data()
st.title('ResearchHub')
st.caption('Personalized scientific paper discovery using CiteULike-a')
st.sidebar.header('Researcher profile')
user = st.sidebar.selectbox('Researcher ID', range(model.n_users))
items = sorted(model.user_items[user])
chosen = st.sidebar.multiselect('Selected / previously read papers', items, default=items[:min(5, len(items))], format_func=lambda i: f"{i}: {p.iloc[i]['raw.title'][:65]}")
method = st.sidebar.selectbox('Recommendation model', ['hybrid', 'content', 'collaborative'])
discovery = st.sidebar.checkbox('Discovery mode')
tab1, tab2, tab3 = st.tabs(['Discover papers', 'Search catalog', 'Evaluation'])
with tab1:
    st.subheader('Top recommendations')
    for x in model.recommend(user=user, seed=chosen, method=method, k=10, discovery=discovery):
        with st.container(border=True):
            st.markdown(f"**{x['title']}**")
            st.caption(x['explanation'])
            with st.expander('Abstract and tags'):
                st.write(x['abstract'] or 'No abstract available.')
                st.write(x['tags'] or 'No tags')
with tab2:
    query = st.text_input('Search titles, abstracts, and tags')
    if query:
        for _, row in p[p.text.str.contains(query.lower(), regex=False, na=False)].head(30).iterrows():
            st.markdown(f"**{row['raw.title']}** — {row['raw.abstract'][:400]}…")
with tab3:
    st.write('Per-user leave-one-out holdout. Held-out bookmarks are excluded from training.')
    if st.button('Run evaluation'):
        with st.spinner('Evaluating…'):
            st.dataframe(evaluate(p, r), hide_index=True)
st.sidebar.caption('CiteULike-a · 5,551 users · 16,980 papers · 204,987 bookmarks')
