from solve import *
o=np.load(work/'scores.npz',allow_pickle=True);ids=o['ids'];strings=o['strings'];orig=.5*(o['base']+o['stack']);z=np.load(work/'v2_scores.npz');g=np.load(work/'chat_gate.npy');sv=(D.vertical.values=='Services');vs=sv & (np.arange(len(D))>=nt)&(np.arange(len(D))<nt+nv);truth=D.target.values[vs];T=sum(truth!='NONE');bd=np.r_[0,np.flatnonzero(np.diff(ids))+1,len(ids)];basev=pd.read_csv(work/'validation_v1.csv',dtype=str,keep_default_na=False);baset=pd.read_csv(work/'answer_v1.csv',dtype=str,keep_default_na=False)
sets={'orig':orig,'weighted':z['weighted'],'blend':.25*orig+.75*z['weighted'],'blend50':.5*orig+.5*z['weighted'],'ensemble':.5*orig+.5*np.mean([z[k] for k in z.files],axis=0),'domain':z['domain']}
gates={'cb':g[:,3],'lr':g[:,0],'mix':.65*g[:,3]+.35*g[:,0]}
rs=[]
for nm,s in sets.items():
 best=np.full(len(D),'NONE',object);prob=np.zeros(len(D));
 for a,b in zip(bd[:-1],bd[1:]):
  if not sv[ids[a]]:continue
  j=a+np.argmax(s[a:b]);best[ids[j]]=strings[j];prob[ids[j]]=s[j]
 for gn,gate in gates.items():
  for power in [.0,.25,.5,.75,1,1.5,2,4]:
   p=prob*np.maximum(gate,1e-8)**power;bp=best[vs];pp=p[vs]
   opts=[]
   for th in np.arange(.01,.81,.005):
    m=(pp>=th)&(bp!='NONE');C=sum(m&(bp==truth));f=2*C/(sum(m)+T);opts.append((f,float(th),int(C),int(sum(m))))
   opt=max(opts);rs.append((opt[0],nm,gn,power,opt[1],opt[2],opt[3],best,p,opts))
for r in sorted(rs,key=lambda r:r[0],reverse=True)[:30]:print(r[:7])

r=max(rs,key=lambda r:r[0]);f,nm,gn,pow,th,C,P,best,p,opts=r; print('BEST',r[:7]); print('near',[(round(a,4),round(b,3),c,d) for a,b,c,d in opts if abs(b-th)<.03]);
np.savez(work/'selection_best.npz',best=best,p=p,th=th)
