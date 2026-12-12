import re,json,math,os,pickle
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from scipy.sparse import hstack
from catboost import CatBoostClassifier
from pathlib import Path
work=Path('/mnt/data/avito_work'); base=Path('/mnt/data/avito_data')
tr,va,te=[pd.read_csv(base/f'{s}.csv',dtype=str,keep_default_na=False) for s in ['train','val','test']]; D=pd.concat([tr,va,te],ignore_index=True);D.target=D.target.fillna('NONE'); nt=len(tr);nv=len(va)
N=r'\d+(?:(?:[.,]\d+)|(?:[ \u00a0\u202f]+\d{3}(?!\d)))*'
num=re.compile(N); unit=re.compile(r'[ \t\u00a0\u202f]*(?:миллион(?:ов|а)?|милион(?:а)?|мильон|милл?|млн|мл|лям(?:ов|а)?|лимон(?:а)?|тысяч(?:ами|а|и|у|е)?|тысч|тыс|тыщ(?:а|у|и)?|тыч|тисич|тисяч|тис|тсч|тыр|тым|тч|тр|т|кк|к|k|м|л|сот|десятка|штук|лур|рэ|рублей|рубля|рубль|рубле|руб|рт|р|₽|\$|€|дирхам|ҳазор)(?![а-яёa-z])',re.I)
wordlist=sorted(set(t.lower() for t in tr.target if t!='NONE' and not re.search(r'\d',t)),key=len,reverse=True)
wordpat=re.compile(r'(?<!\w)(?:'+'|'.join(map(re.escape,wordlist))+r')(?!\w)',re.I)
extra=re.compile(r'(?i)(?:\s*[-–]\s*(?:ку|к|тр)|\s*/\s*(?:мес(?:яц)?|час)|\s+в месяц|\s*\+\s*(?:ку|счетчики|коммуналка)|\s+с ку|\s+за (?:квадрат|кв м|человека|куб))\b')
def candidates(t):
 spans=set()
 def add(a,b):
  while b>a and t[b-1].isspace():b-=1
  if b>a and b-a<60:spans.add((a,b))
 def suffix(a,b,depth=0):
  add(a,b)
  if depth>=3:return
  if b<len(t) and t[b]=='.':add(a,b+1)
  for p in [b]+([b+1] if b<len(t) and t[b]=='.' else []):
   m=unit.match(t,p)
   if m:
    e=m.end();suffix(a,e,depth+1)
    if re.search(r'мл|мил|лям|^\s*м$',m.group(),re.I):
     n=re.match(r'\s*'+N,t[e:])
     if n:suffix(a,e+n.end(),depth+1)
   m=extra.match(t,p)
   if m:add(a,m.end())
 for m in num.finditer(t):
  a,b=m.span();suffix(a,b)
  for sep in re.finditer(r'[., \u00a0\u202f]+',m.group()):
   x=a+sep.start();z=a+sep.end();add(a,x)
   if t[z:b].isdigit():suffix(z,b)
  rg=re.match(r'\s*[-–/]\s*'+N,t[b:])
  if rg:suffix(a,b+rg.end())
 for m in wordpat.finditer(t):
  a,b=m.span();suffix(a,b);n=re.match(r'\s*'+N,t[b:])
  if n:suffix(a,b+n.end())
 for m in re.finditer(r'(?i)(?<!\w)(?:миллион|лям|мил|тысяч|тыс|рубля)(?: +за)? +(?=\d)',t):
  n=num.match(t,m.end())
  if n:suffix(m.start(),n.end())
 return sorted(spans)
def numeric(s):
 z=num.search(s)
 if not z:return 0.
 a=re.sub(r'\s','',z.group());bits=re.split('[.,]',a)
 try:x=float(''.join(bits) if len(bits)>1 and all(len(b)==3 for b in bits[1:]) else '.'.join(bits[:2]))
 except:return 0.
 if not math.isfinite(x):return 0.
 t=s[z.end():].lower().strip()
 if re.match(r'мл|мил|лям|лимон|м(?:\b|\.)',t):x*=1e6
 elif re.match(r'ты|т[рсч.]?\b|к\b|k\b|тр|тис',t):x*=1000
 return min(x,1e16)
patterns=[r'\bза\s*$',r'\bдо\s*$',r'макс|потолок|предел|бюджет|располага|на руках|в карман|имеется|есть только|есть всего|у меня',r'забер|возьм|купл|покуп|приобр|готов|отдад|отда[её]ш|отдать|уступ|соглас|предлаг|продад|продашь|подойдет|подойдёт|рассмотр|устро|интерес|реально|можно|возмож|получится|смож|сдела|пойдет|пойдёт|дам\b|даю\b|забрать',r'торг|скид|сниж|сброс|скин|дешев|дорого',r'достав|пересыл|почт',r'обмен|доплат|плюс|разниц',r'пробег|км\b|километр|год[ауе]?\b|двигател|мотор|куб|размер|мм\b|см\b|метр|квадрат|соток|этаж|комнат|гектар',r'час|минут|секунд|утра|вечера|сегодня|завтра|дата|месяц|недел|дн[яей]|лет\b',r'номер|телефон|ватсап|whatsapp|адрес|улиц|артикул|модель',r'цен[аыуеой]|стоимост|стоит|сколько|сумм|денег|деньг|руб|тысяч',r'аванс|задат|взнос|рассроч|кредит|ипотек|платеж|платёж|депозит|залог',r'видел|наш[её]л|прода[её]т|другой|другие|рынок|стоят|купил|брал|брали|было|объявлен|у вас',r'нет\b|не могу|не подходит|не устраивает|не готов|не интересно|дорого',r'соглас|давайте|договор|приезж|беру|забираю|ок\b|хорошо|подойдет|подойдёт',r'налич|налом|нал\b|перевод|оплат|запла|платить',r'\?']
rx=[re.compile(p,re.I) for p in patterns]
numre=re.compile(r'\d+(?:[.,]\d+)*')
def norm(s):return re.sub(r'\s+',' ',numre.sub(' NUM ',s.lower())).strip()
def clean(s):return s.encode('utf-8','replace').decode('utf-8')
def context(row,ix):
 ms=json.loads(row.payload); out=[];buyer=[i for i,m in enumerate(ms) if not m['side']];v=['Goods','Transport','Realty','Services'].index(row.vertical)
 for i in buyer:
  t=ms[i]['text'];cs=candidates(t)
  if not cs:continue
  p=next((m['text'] for m in reversed(ms[:i]) if m['side']),'')[-150:];q=next((m['text'] for m in ms[i+1:] if m['side']),'')[:150];pb=next((m['text'] for m in reversed(ms[:i]) if not m['side']),'')[-100:];nb=next((m['text'] for m in ms[i+1:] if not m['side']),'')[:100]
  for a,b in cs:
   s=t[a:b];l=t[:a];r=t[b:];x=numeric(s); ln=l[-60:];rn=r[:60];shape=re.sub(r'\d','D',s.lower())
   txt=clean('V'+str(v)+' '+norm(ln)+' CAND '+norm(s)+' ENDCAND '+norm(rn)+' PREVSELL '+norm(p)+' PREVBUY '+norm(pb)+' NEXTSELL '+norm(q)+' NEXTBUY '+norm(nb))
   txt2=clean('V'+str(v)+' '+norm(ln[-45:])+' <'+shape+'> '+norm(rn[:45]))
   f=[v,i,len(ms),i/max(1,len(ms)),len(buyer),len(t),a,b,len(s),a/max(1,len(t)),(len(t)-b)/max(1,len(t)),len(cs),math.log10(1+x),x>0,x>=1000,x>=100000,x<10,x==round(x),x%10==0,x%100==0,len(re.findall(r'\d',s)),len(re.findall(r'\d+',s)),sum(c.isalpha() for c in s),s.count(' '),s.count('.'),s.count(','),s[-1].isdigit(),s[-1]=='.',s[0].isdigit(),a==0,b==len(t),not l.strip(),not r.strip(),bool(re.match(r'\w',r)),bool(l and l[-1].isalnum()),bool(re.search(r'[.,:/-]\s*$',l)),bool(re.match(r'\s*[.,:/-]\s*\d',r)),bool(re.search(r'\d\s*[-–]\s*$',l)),bool(re.match(r'\s*[-–]\s*\d',r)),sum(aa==a for aa,bb in cs),sum(bb==b for aa,bb in cs),sum(aa==a and bb>b for aa,bb in cs),sum(aa==a and bb<b for aa,bb in cs),len(p),len(q),len(pb),len(nb),sum(c.isdigit() for c in p),sum(c.isdigit() for c in q),t.count('?'),s.isdigit(),bool(re.search(r'\d',s))]
   for ss in [ln[-35:],rn[:35],t,p,q,pb,nb]:f.extend(bool(z.search(ss)) for z in rx)
   out.append([ix,s,txt,txt2,f,x,i,int(s==row.target and row.target!='NONE')])
 if out:
  xs=[c[5] for c in out];mx=max(xs);unique=set(xs)
  for c in out:
   x=c[5];c[4].extend([len(out),len(unique),math.log10(1+mx),x==mx,x/(mx+1),sum(xx>x for xx in xs),sum(xx==x for xx in xs),sum(cc[1]==c[1] for cc in out),sum(cc[6]==c[6] for cc in out)])
 return out

def eval_select(sc,ids,strings):
 best=np.full(len(D),'NONE',object);prob=np.zeros(len(D));bd=np.r_[0,np.flatnonzero(np.diff(ids))+1,len(ids)]
 for a,b in zip(bd[:-1],bd[1:]):
  j=a+np.argmax(sc[a:b]);best[ids[j]]=strings[j];prob[ids[j]]=sc[j]
 pred=np.full(len(D),'NONE',object);out={};thresholds={}
 for v in ['Goods','Transport','Realty','Services']:
  mask=(D.vertical.values==v)&(np.arange(len(D))>=nt)&(np.arange(len(D))<nt+nv);truth=D.target.values[mask];bp=best[mask];pp=prob[mask];T=sum(truth!='NONE');opts=[]
  for th in np.arange(.04,.91,.01):
   p=(pp>=th)&(bp!='NONE');C=sum(p&(bp==truth));opts.append((2*C/(sum(p)+T),th))
  f,th=max(opts);thresholds[v]=th;out[v]=f;vm=(D.vertical.values==v)&(prob>=th);pred[vm]=best[vm]
 return np.mean(list(out.values())),out,thresholds,pred,best,prob

def save(sc,ids,strings):
 result=eval_select(sc,ids,strings);print('RESULT',result[:3],flush=True);pred=result[3];pd.DataFrame({'chat_id':te.chat_id,'target_price':pred[nt+nv:]}).to_csv('/mnt/data/answer.csv',index=False,encoding='utf-8');va.assign(pred=pred[nt:nt+nv],confidence=result[5][nt:nt+nv],best=result[4][nt:nt+nv]).to_csv(work/'validation.csv',index=False);return result
if __name__=='__main__':
 cache=work/'candidates.pkl'
 if cache.exists():R=pickle.load(open(cache,'rb'))
 else:
  R=[]
  for i,row in enumerate(D.itertuples(index=False)):
   R.extend(context(row,i))
  pickle.dump(R,open(cache,'wb'))
 ids=np.array([r[0] for r in R]);strings=np.array([r[1] for r in R],object);y=np.array([r[-1] for r in R]);F=np.asarray([r[4] for r in R],dtype=np.float32);train=ids<nt;val=(ids>=nt)&(ids<nt+nv)
 print('candidates',len(R),'oracle',len(np.unique(ids[train&(y==1)])),len(np.unique(ids[val&(y==1)])),'positives',sum(tr.target!='NONE'),sum(va.target!='NONE'),flush=True)

 model=CatBoostClassifier(iterations=450,depth=7,learning_rate=.1,thread_count=4,verbose=100,random_seed=42,allow_writing_files=False)
 model.fit(F[train],y[train],eval_set=(F[val],y[val]),early_stopping_rounds=60);base_score=model.predict_proba(F)[:,1];best=save(base_score,ids,strings)[0]
 Xs=[]
 for col,an,ngr,cap in [(2,'word',(1,2),70000),(3,'char',(2,5),90000)]:
  texts=[r[col] for r in R];v=TfidfVectorizer(analyzer=an,ngram_range=ngr,min_df=3,max_features=cap,sublinear_tf=True,dtype=np.float32,token_pattern=r'(?u)\b\w+\b|[^\w\s]');v.fit([texts[i] for i in np.flatnonzero(train)]);Xs.append(v.transform(texts));print('vectorized',col,Xs[-1].shape,flush=True)
 ti=np.flatnonzero(train);ni=np.flatnonzero(~train);folds=list(GroupKFold(3).split(ti,y[ti],ids[ti]));lin=[]
 for X in Xs:
  pr=np.zeros(len(R))
  for a,b in folds:
   clf=LogisticRegression(C=8,solver='liblinear',max_iter=80,random_state=10);clf.fit(X[ti[a]],y[ti[a]]);pr[ti[b]]=clf.decision_function(X[ti[b]]);pr[ni]+=clf.decision_function(X[ni])/len(folds)
  lin.append(pr);print('linear done',flush=True)
 L=np.asarray(lin).T.astype(np.float32);ex=np.zeros((len(R),8),np.float32);bd=np.r_[0,np.flatnonzero(np.diff(ids))+1,len(ids)]
 for a,b in zip(bd[:-1],bd[1:]):
  z=L[a:b];ex[a:b,:2]=z.max(axis=0)-z;ex[a:b,2:4]=(z[None,:,:]>z[:,None,:]).sum(axis=1);ex[a:b,4:6]=z.max(axis=0);ex[a:b,6:8]=z-z.mean(axis=0)
 A=np.column_stack([F,L,ex]);print('stack',A.shape,flush=True)
 model=CatBoostClassifier(iterations=700,depth=7,learning_rate=.075,l2_leaf_reg=6,thread_count=4,verbose=100,random_seed=42,allow_writing_files=False)
 model.fit(A[train],y[train],eval_set=(A[val],y[val]),early_stopping_rounds=90);sc=model.predict_proba(A)[:,1]
 for w in [1,.85,.7,.5]:
  s=w*sc+(1-w)*base_score;res=eval_select(s,ids,strings);print('blend',w,res[:3],flush=True)
  if res[0]>best:best=save(s,ids,strings)[0]
 np.savez(work/'scores.npz',ids=ids,strings=strings,base=base_score,stack=sc)
