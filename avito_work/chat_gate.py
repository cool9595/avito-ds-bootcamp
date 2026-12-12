import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='4'
from solve import *
from scipy.special import expit
from scipy.sparse import hstack
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
z=np.load(work/'new_features.npz');L=z['L'];G=z['G'];o=np.load(work/'scores.npz',allow_pickle=True);ids=o['ids'];strings=o['strings'];orig=.5*(o['base']+o['stack']);sv=D.vertical.values=='Services';ixs=np.flatnonzero(sv);Xtxt=[];Q=[];Y=D.target.values[ixs]!='NONE';ti=ixs<nt;vi=(ixs>=nt)&(ixs<nt+nv)
for ix in ixs:
 ms=json.loads(D.payload.iloc[ix]);bt=' '.join(m['text'] for m in ms if not m['side']);st=' '.join(m['text'] for m in ms if m['side']);
 Xtxt.append(clean(' '.join((' B ' if not m['side'] else ' S ')+norm(m['text']) for m in ms)))
 k=np.flatnonzero(ids==ix);l=L[k];gg=G[k];q=[len(ms),len(bt),len(st),len(k),sum(not m['side'] for m in ms),len(re.findall(r'\d+',bt)),len(re.findall(r'\d+',st))];q+=list(l.max(axis=0) if len(k) else np.full(L.shape[1],-12.));q+=list(l.mean(axis=0) if len(k) else np.full(L.shape[1],-12.));q+=list(gg.max(axis=0) if len(k) else np.zeros(G.shape[1]));Q.append(q)
Q=np.array(Q,np.float32);Xs=[]
for an,ng,cap in [('word',(1,2),45000),('char',(3,5),55000)]:
 v=TfidfVectorizer(analyzer=an,ngram_range=ng,min_df=3,max_features=cap,sublinear_tf=True,dtype=np.float32);v.fit([Xtxt[k] for k in np.flatnonzero(ti)]);Xs.append(v.transform(Xtxt));print('gate features',an,Xs[-1].shape,flush=True)

scaler=StandardScaler();Q=scaler.fit_transform(Q[ti]) if False else scaler.fit(Q[ti]).transform(Q);X=hstack(Xs+[Q*.2]).tocsr();pr=[]
for c in [.1,1,5]:
 m=LogisticRegression(C=c,solver='liblinear',max_iter=100);m.fit(X[ti],Y[ti]);p=m.predict_proba(X)[:,1];print('gate LR',c,average_precision_score(Y[vi],p[vi]),flush=True);pr.append(p)

m=CatBoostClassifier(iterations=350,depth=5,learning_rate=.06,verbose=False,thread_count=4,allow_writing_files=False);m.fit(Q[ti],Y[ti]);p=m.predict_proba(Q)[:,1];print('gate CB',average_precision_score(Y[vi],p[vi]),flush=True);pr.append(p)
P=np.zeros((len(D),len(pr)));P[ixs]=np.array(pr).T;np.save(work/'chat_gate.npy',P)
