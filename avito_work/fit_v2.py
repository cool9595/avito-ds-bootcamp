import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='4'
from solve import *
R=pickle.load(open(work/'candidates.pkl','rb'));ids=np.array([r[0] for r in R]);strings=np.array([r[1] for r in R],object);y=np.array([r[-1] for r in R]);F=np.asarray([r[4] for r in R],dtype=np.float32)
train=ids<nt;val=(ids>=nt)&(ids<nt+nv);service=D.vertical.values[ids]=='Services'
old=np.load(work/'scores.npz',allow_pickle=True);orig=.5*(old['base']+old['stack']);z=np.load(work/'new_features.npz');G=z['G'];L=z['L'];bd=np.r_[0,np.flatnonzero(np.diff(ids))+1,len(ids)];ex=np.zeros((len(R),L.shape[1]*3),np.float32)
for a,b in zip(bd[:-1],bd[1:]):
 w=L[a:b];ex[a:b]=np.column_stack([w.max(axis=0)-w,w-w.mean(axis=0),np.broadcast_to(w.max(axis=0),w.shape)])
A=np.column_stack([F,G,L,ex]);print('A',A.shape,flush=True)

sv=(D.vertical.values=='Services');vs=sv & (np.arange(len(D))>=nt)&(np.arange(len(D))<nt+nv);truth=D.target.values[vs];T=sum(truth!='NONE')
def evaluate(s):
 best=np.full(len(D),'NONE',object);prob=np.zeros(len(D));
 for a,b in zip(bd[:-1],bd[1:]):
  if not service[a]:continue
  j=a+np.argmax(s[a:b]);best[ids[j]]=strings[j];prob[ids[j]]=s[j]
 bp=best[vs];pp=prob[vs];ls=[]
 for th in np.arange(.05,.81,.01):
  p=(pp>=th)&(bp!='NONE');C=sum(p&(bp==truth));ls.append((2*C/(sum(p)+T),float(th),int(C),int(sum(p))))
 opt=max(ls);return opt,best,prob,ls
scores={}
for name,weight,depth,it in [('general',1,7,500),('weighted',5,6,550),('heavy',12,6,500),('domain',0,5,500)]:
 trm=train if weight else train&service;w=np.where(service[trm],weight,1.) if weight else None
 m=CatBoostClassifier(iterations=it,depth=depth,learning_rate=.07,l2_leaf_reg=6,thread_count=4,verbose=False,random_seed=17,allow_writing_files=False)
 m.fit(A[trm],y[trm],sample_weight=w);s=m.predict_proba(A)[:,1];scores[name]=s;print(name,evaluate(s)[0],flush=True)
 np.savez(work/'v2_scores.npz',**scores)
for name,s in list(scores.items())+[('avg',np.mean(list(scores.values()),axis=0)),('avg2',np.mean([scores['general'],scores['weighted'],scores['heavy']],axis=0))]:
 for w in [0,.25,.5,.75,1]:
  sc=w*orig+(1-w)*s;opt,*_=evaluate(sc);print('blend',name,w,opt,flush=True)
