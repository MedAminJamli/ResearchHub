"""Local API for the ResearchHub React client."""
from __future__ import annotations
import hashlib, secrets, sqlite3, os, smtplib, time
from email.message import EmailMessage
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.sessions import SessionMiddleware
from authlib.integrations.starlette_client import OAuth
from pydantic import BaseModel, Field
from researchhub import ROOT, Recommender, load_dataset
from dotenv import load_dotenv
load_dotenv(ROOT/'.env')

DB=ROOT/'researchhub_users.sqlite3'
app=FastAPI(title='ResearchHub API',version='1.0')
app.add_middleware(CORSMiddleware,allow_origins=['http://localhost:5173','http://127.0.0.1:5173'],allow_credentials=True,allow_methods=['*'],allow_headers=['*'])
app.add_middleware(SessionMiddleware,secret_key=os.getenv('SESSION_SECRET','change-this-local-development-secret'))
oauth=OAuth()
if os.getenv('GOOGLE_CLIENT_ID') and os.getenv('GOOGLE_CLIENT_SECRET'):
    oauth.register(name='google',client_id=os.getenv('GOOGLE_CLIENT_ID'),client_secret=os.getenv('GOOGLE_CLIENT_SECRET'),server_metadata_url='https://accounts.google.com/.well-known/openid-configuration',client_kwargs={'scope':'openid email profile'})
if os.getenv('MICROSOFT_CLIENT_ID') and os.getenv('MICROSOFT_CLIENT_SECRET'):
    tenant=os.getenv('MICROSOFT_TENANT','common')
    oauth.register(name='microsoft',client_id=os.getenv('MICROSOFT_CLIENT_ID'),client_secret=os.getenv('MICROSOFT_CLIENT_SECRET'),server_metadata_url=f'https://login.microsoftonline.com/{tenant}/v2.0/.well-known/openid-configuration',client_kwargs={'scope':'openid email profile User.Read'})
papers,ratings=load_dataset()
model=Recommender.load() if (ROOT/'researchhub_model.joblib').exists() else Recommender(papers,ratings)

def db():
    c=sqlite3.connect(DB); c.row_factory=sqlite3.Row; return c
def init():
    with db() as c:
        c.execute('CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY,email TEXT UNIQUE NOT NULL,name TEXT NOT NULL,salt TEXT NOT NULL,pwhash TEXT NOT NULL,created TEXT DEFAULT CURRENT_TIMESTAMP)')
        cols={r['name'] for r in c.execute('PRAGMA table_info(users)').fetchall()}
        if 'verified' not in cols: c.execute('ALTER TABLE users ADD COLUMN verified INTEGER NOT NULL DEFAULT 1')
        c.execute('CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY,user_id INTEGER NOT NULL REFERENCES users(id),created TEXT DEFAULT CURRENT_TIMESTAMP)')
        c.execute('CREATE TABLE IF NOT EXISTS preferences(user_id INTEGER NOT NULL,paper_id INTEGER NOT NULL,kind TEXT NOT NULL CHECK(kind IN (\'read\',\'interest\')),updated TEXT DEFAULT CURRENT_TIMESTAMP,PRIMARY KEY(user_id,paper_id,kind))')
        c.execute('CREATE TABLE IF NOT EXISTS email_verifications(token_hash TEXT PRIMARY KEY,user_id INTEGER NOT NULL,expires INTEGER NOT NULL)')
init()
def pw_hash(password,salt): return hashlib.scrypt(password.encode(),salt=bytes.fromhex(salt),n=2**14,r=8,p=1).hex()
def current(authorization:Optional[str]):
    if not authorization or not authorization.startswith('Bearer '): raise HTTPException(401,'Please sign in.')
    with db() as c: row=c.execute('SELECT users.id,email,name FROM sessions JOIN users ON users.id=sessions.user_id WHERE token=?',(authorization[7:],)).fetchone()
    if not row: raise HTTPException(401,'Session expired. Please sign in again.')
    return dict(row)
class Auth(BaseModel): email:str; password:str=Field(min_length=8); name:str=''
class SavePapers(BaseModel): paper_ids:list[int]; kind:str='read'

def send_verification(email,name,raw_token):
    host=os.getenv('SMTP_HOST'); user=os.getenv('SMTP_USER'); password=os.getenv('SMTP_PASSWORD'); sender=os.getenv('SMTP_FROM',user or '')
    if not all((host,user,password,sender)): raise HTTPException(503,'Email delivery is not configured yet. Set SMTP_HOST, SMTP_USER, SMTP_PASSWORD, and SMTP_FROM in .env.')
    link=os.getenv('BACKEND_URL','http://127.0.0.1:8000')+'/api/verify?token='+raw_token
    msg=EmailMessage(); msg['Subject']='Confirm your ResearchHub account'; msg['From']=sender; msg['To']=email
    msg.set_content(f"Hello {name},\n\nConfirm your ResearchHub email address using this link (valid for 30 minutes):\n{link}\n\nIf you did not create this account, you can ignore this message.")
    try:
        with smtplib.SMTP(host,int(os.getenv('SMTP_PORT','587')),timeout=20) as smtp:
            smtp.starttls(); smtp.login(user,password); smtp.send_message(msg)
    except Exception as exc: raise HTTPException(502,'Could not send the confirmation email. Check SMTP settings.') from exc

@app.post('/api/register')
def register(x:Auth):
    email=x.email.strip().lower()
    if '@' not in email or '.' not in email.rsplit('@',1)[-1]: raise HTTPException(400,'Enter a valid email address.')
    salt=secrets.token_hex(16); verify_token=secrets.token_urlsafe(32); name=x.name.strip() or email.split('@')[0]
    try:
        with db() as c:
            cur=c.execute('INSERT INTO users(email,name,salt,pwhash,verified) VALUES(?,?,?,?,0)',(email,name,salt,pw_hash(x.password,salt)))
            c.execute('INSERT INTO email_verifications(token_hash,user_id,expires) VALUES(?,?,?)',(hashlib.sha256(verify_token.encode()).hexdigest(),cur.lastrowid,int(time.time())+1800))
    except sqlite3.IntegrityError: raise HTTPException(409,'An account with that email already exists.')
    try: send_verification(email,name,verify_token)
    except HTTPException:
        with db() as c:
            c.execute('DELETE FROM email_verifications WHERE user_id=?',(cur.lastrowid,))
            c.execute('DELETE FROM users WHERE id=?',(cur.lastrowid,))
        raise
    return {'verification_required':True,'message':'Check your email for a confirmation link.'}
@app.post('/api/resend-verification')
def resend_verification(x:Auth):
    email=x.email.strip().lower()
    with db() as c: u=c.execute('SELECT id,name,verified FROM users WHERE email=?',(email,)).fetchone()
    if not u or u['verified']: return {'message':'If that account needs confirmation, a new email has been sent.'}
    raw=secrets.token_urlsafe(32)
    with db() as c:
        c.execute('DELETE FROM email_verifications WHERE user_id=?',(u['id'],))
        c.execute('INSERT INTO email_verifications(token_hash,user_id,expires) VALUES(?,?,?)',(hashlib.sha256(raw.encode()).hexdigest(),u['id'],int(time.time())+1800))
    send_verification(email,u['name'],raw)
    return {'message':'A new confirmation link has been sent.'}
@app.get('/api/verify')
def verify_email(token:str):
    digest=hashlib.sha256(token.encode()).hexdigest()
    with db() as c:
        row=c.execute('SELECT user_id,expires FROM email_verifications WHERE token_hash=?',(digest,)).fetchone()
        if not row or row['expires']<int(time.time()): raise HTTPException(400,'This confirmation link is invalid or expired. Register again or request a new link.')
        c.execute('UPDATE users SET verified=1 WHERE id=?',(row['user_id'],)); c.execute('DELETE FROM email_verifications WHERE user_id=?',(row['user_id'],))
    return RedirectResponse(os.getenv('FRONTEND_URL','http://127.0.0.1:5173')+'/?verified=1')
@app.post('/api/login')
def login(x:Auth):
    with db() as c: u=c.execute('SELECT * FROM users WHERE email=?',(x.email.strip().lower(),)).fetchone()
    if not u or not secrets.compare_digest(pw_hash(x.password,u['salt']),u['pwhash']): raise HTTPException(401,'Email or password is incorrect.')
    if not u['verified']: raise HTTPException(403,'Confirm your email address before signing in.')
    token=secrets.token_urlsafe(32)
    with db() as c: c.execute('INSERT INTO sessions(token,user_id) VALUES(?,?)',(token,u['id']))
    return {'token':token,'user':{'id':u['id'],'email':u['email'],'name':u['name']}}

def issue_oauth_session(email,name):
    email=(email or '').strip().lower()
    if not email: raise HTTPException(400,'The identity provider did not return an email address.')
    with db() as c:
        u=c.execute('SELECT id,email,name FROM users WHERE email=?',(email,)).fetchone()
        if u is None:
            salt=secrets.token_hex(16); c.execute('INSERT INTO users(email,name,salt,pwhash,verified) VALUES(?,?,?,?,1)',(email,name or email.split('@')[0],salt,pw_hash(secrets.token_urlsafe(32),salt)))
            u=c.execute('SELECT id,email,name FROM users WHERE email=?',(email,)).fetchone()
        else: c.execute('UPDATE users SET verified=1 WHERE id=?',(u['id'],))
        token=secrets.token_urlsafe(32); c.execute('INSERT INTO sessions(token,user_id) VALUES(?,?)',(token,u['id']))
    return RedirectResponse(os.getenv('FRONTEND_URL','http://127.0.0.1:5173')+'/#oauth_token='+token)
@app.get('/api/auth/google')
async def google_start(request:Request):
    if not os.getenv('GOOGLE_CLIENT_ID'): raise HTTPException(503,'Google sign-in is not configured. Add GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET to .env.')
    return await oauth.google.authorize_redirect(request,str(request.url_for('google_callback')))
@app.get('/api/auth/google/callback',name='google_callback')
async def google_callback(request:Request):
    token=await oauth.google.authorize_access_token(request); info=token.get('userinfo') or await oauth.google.userinfo(token=token)
    return issue_oauth_session(info.get('email'),info.get('name'))
@app.get('/api/auth/microsoft')
async def microsoft_start(request:Request):
    if not os.getenv('MICROSOFT_CLIENT_ID'): raise HTTPException(503,'Microsoft sign-in is not configured. Add MICROSOFT_CLIENT_ID and MICROSOFT_CLIENT_SECRET to .env.')
    return await oauth.microsoft.authorize_redirect(request,str(request.url_for('microsoft_callback')))
@app.get('/api/auth/microsoft/callback',name='microsoft_callback')
async def microsoft_callback(request:Request):
    token=await oauth.microsoft.authorize_access_token(request); info=token.get('userinfo')
    if not info: info=(await oauth.microsoft.get('https://graph.microsoft.com/oidc/userinfo',token=token)).json()
    return issue_oauth_session(info.get('email') or info.get('preferred_username'),info.get('name'))
@app.get('/api/me')
def me(authorization:Optional[str]=Header(None)):
    u=current(authorization)
    with db() as c: rows=c.execute('SELECT paper_id,kind FROM preferences WHERE user_id=?',(u['id'],)).fetchall()
    u['read_ids']=[r['paper_id'] for r in rows if r['kind']=='read']; u['interest_ids']=[r['paper_id'] for r in rows if r['kind']=='interest']
    return u
@app.post('/api/logout')
def logout(authorization:Optional[str]=Header(None)):
    current(authorization)
    with db() as c: c.execute('DELETE FROM sessions WHERE token=?',(authorization[7:],))
    return {'ok':True}
@app.put('/api/preferences')
def save_preferences(x:SavePapers,authorization:Optional[str]=Header(None)):
    u=current(authorization)
    if x.kind not in ('read','interest'): raise HTTPException(400,'kind must be read or interest')
    ids=sorted(set(int(i) for i in x.paper_ids if 0<=int(i)<model.n))
    with db() as c:
        c.execute('DELETE FROM preferences WHERE user_id=? AND kind=?',(u['id'],x.kind))
        c.executemany('INSERT INTO preferences(user_id,paper_id,kind) VALUES(?,?,?)',[(u['id'],i,x.kind) for i in ids])
    return {'paper_ids':ids,'kind':x.kind}
@app.get('/api/papers')
def search(q:str='',limit:int=30,offset:int=0):
    d=papers
    if q.strip(): d=d[d.text.str.contains(q.strip().lower(),regex=False,na=False)]
    d=d.iloc[offset:offset+min(limit,100)]
    return [{'id':int(i),'title':str(row['raw.title'] or row['title']),'abstract':str(row['raw.abstract']),'tags':str(row.get('tags',''))} for i,row in d.iterrows()]
@app.get('/api/papers/{paper_id}')
def paper(paper_id:int):
    if not 0<=paper_id<model.n: raise HTTPException(404,'Paper not found')
    row=papers.iloc[paper_id]
    return {'id':paper_id,'title':str(row['raw.title'] or row['title']),'abstract':str(row['raw.abstract']),'tags':str(row.get('tags',''))}
@app.get('/api/recommendations')
def recommend(method:str='hybrid',mode:str='interest',limit:int=10,authorization:Optional[str]=Header(None)):
    u=current(authorization)
    with db() as c: rows=c.execute('SELECT paper_id,kind FROM preferences WHERE user_id=?',(u['id'],)).fetchall()
    read={r['paper_id'] for r in rows if r['kind']=='read'}; interests={r['paper_id'] for r in rows if r['kind']=='interest'}
    seeds=interests or read
    recs=model.recommend(user=None,seed=seeds,method=method,k=min(10,max(1,limit)),discovery=(mode=='discovery'),exclude=read)
    return {'profile_size':len(seeds),'mode':mode,'recommendations':recs}
