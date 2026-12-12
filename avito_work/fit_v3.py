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
size=np.zeros(len(R));pos=np.zeros(len(R))
for a,b in zip(bd[:-1],bd[1:]):
 size[a:b]=b-a;pos[a:b]=max(1,sum(y[a:b]))
for name,depth,it,wt in [('group',7,550,1),('deep',8,600,0)]:
 w=np.where(y==1,1/pos,1/np.sqrt(size))*np.where(service,2.5,1.) if wt else None
 m=CatBoostClassifier(iterations=it,depth=depth,learning_rate=.07,l2_leaf_reg=6,thread_count=4,verbose=False,random_seed=123+wt,allow_writing_files=False)
 m.fit(A[train],y[train],sample_weight=w[train] if wt else None);s=m.predict_proba(A)[:,1];scores[name]=s;print(name,eval_select(s,ids,strings)[:3],flush=True);np.savez(work/'v3_scores.npz',**scores)
