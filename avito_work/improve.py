import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='4'
from solve import *
R=pickle.load(open(work/'candidates.pkl','rb'))
ids=np.array([r[0] for r in R]);strings=np.array([r[1] for r in R],object);y=np.array([r[-1] for r in R]);F=np.asarray([r[4] for r in R],dtype=np.float32)
train=ids<nt;val=(ids>=nt)&(ids<nt+nv);service=D.vertical.values[ids]=='Services'
old=np.load(work/'scores.npz',allow_pickle=True);orig=.5*(old['base']+old['stack']); assert np.array_equal(old['ids'],ids) and np.array_equal(old['strings'],strings)
print('service oracle',len(np.unique(ids[val&service&(y==1)])),len(np.unique(ids[train&service&(y==1)])),flush=True)
pats=[r'бюджет\s*(?:на услугу)?\s*(?:до|от)?\s*[:\-]?\s*$',r'бюджет на услугу до\s*:\s*$',r'бюджет на услугу от\s*:\s*$',r'в пределах|ближ[еэ] к|ориентир|рассчитыва|располага|готов.{0,15}плат|соглас.{0,10}на|могу.{0,10}дать|на руки|потолок|минимум|крайн|последн',r'наш[её]л|нашла|нашли|заказал|купил|взял|предложили|сказали|другие|другой|других|уже|на аукцион',r'дорого|дороговато|не устро|не подход|не могу|не готов|не соглас',r'продам|продаю|выкуп|купите|возьм[её]те|готов отдать|готова отдать|на выкуп|купим|покупаем|скуп|ваша цена|сколько дадите',r'правильно.{0,15}пон|правильно ли|верно|так же|это за|входит|получается|итого|в общем|общая сумма',r'тн вэд|инн|артикул|код |снилс|телефон|номер|модель',r'руб|₽|тыс|т\.р|\bцен|стоим|сумм|оплат|платить|бюджет',r'за\s*$',r'до\s*$',r'от\s*$',r'по\s*$',r'за штуку|за час|за день|за слайд|за квадрат|за метр|в час|за м[²2]',r'\b(?:кг|мм|см|м²|м2|км|шт|штук|часов|часа|минут|лет|год|года|комнат|этаж|кв)\b',r'задача составлена|вот подробности|бюджет на услугу',r'в объявлении|указан|написано|написали',r'скидк|сброс|скин|уступ|торг',r'залог|аванс|предоплат|депозит|комисси',r'достав|пересыл',r'обмен|доплат',r'смож|можно|реально|возможно|подойдет|подойдёт|интересно|соглас|устроит|устраивает',r'нет|не\s',r'готов|заберу|беру|куплю|отдам|возьму|предлагаю|давайте',r'стоить|сколько|стоит|цена',r'\bмаксимум\b|\bмакс\b',r'\d\s*[-–]\s*$',r'^\s*[-–]\s*\d',r'^\s*[/\\]\s*(?:час|шт|мес|м|кг)',r'\b\d{1,2}:\d{2}\b']
pat=[re.compile(p,re.I) for p in pats];tokrx=re.compile(r'(?u)\w+|[^\w\s]')
def tok(s):return tokrx.findall(norm(s))
def prefix(s,p):return ' '.join(p+x for x in tok(s))
def nums(s):return [(numeric(s[a:b]),s[a:b]) for a,b in candidates(s) if re.search(r'\d',s[a:b]) and len(s[a:b])<30]
texts=[];texts2=[];G=[];last=-1; prevkey=None
for k,r in enumerate(R):
 ix,s,_,_,_,x,i,_=r
 if ix!=last:
  ms=json.loads(D.payload.iloc[ix]);bms=[m['text'] for m in ms if not m['side']];sms=[m['text'] for m in ms if m['side']];bt=' '.join(bms);st=' '.join(sms);seller_nums=[z for t in sms for z in nums(t)];last=ix;prevkey=None
  glob=[bool(z.search(ss)) for ss in [bt[:5000],st[:5000]] for z in pat]
 if prevkey!=(ix,i):
  t=ms[i]['text'];curspans=candidates(t);si=0;prevkey=(ix,i);p=next((m['text'] for m in reversed(ms[:i]) if m['side']),'');q=next((m['text'] for m in ms[i+1:] if m['side']),'');pn=nums(p);qn=nums(q);msgf=[bool(z.search(ss)) for ss in [t,p,q] for z in pat]
 a,b=curspans[si];si+=1;assert t[a:b]==s
 l=t[:a];rr=t[b:];left=l[-100:];right=rr[:100];shape=re.sub(r'\d','D',s.lower());line=l.rsplit('\n',1)[-1]+s+rr.split('\n',1)[0];v=D.vertical.iloc[ix]
 texts.append(clean(' '.join([v,prefix(' '.join(tok(left)[-14:]),'l_'),prefix(s,'c_'),prefix(' '.join(tok(right)[:14]),'r_'),prefix(p[-150:],'p_'),prefix(q[:150],'q_'),prefix(t[:400],'m_')])))
 texts2.append(clean(v+' '+norm(left[-65:])+' <'+shape+'> '+norm(right[:65])+' PREV '+norm(p[-100:])+' NEXT '+norm(q[:100])))
 fs=glob+msgf+[bool(z.search(ss)) for ss in [left[-40:],right[:40],line] for z in pat]
 fs.extend([len(t),len(bms),len(sms),len(bt),len(st),len(pn),len(qn),len(seller_nums),x>=1e9,x>=1e7,x<100,bool(re.search(r'<[^>]*$',l)) and bool(re.match(r'[^<]*>',rr)),bool(re.search(r'\d$',l)),bool(re.match(r'\d',rr)),len(line),line.strip()==s,len(tok(left)),len(tok(right)),sum(s==z for _,z in pn),sum(s==z for _,z in qn),sum(s==z for _,z in seller_nums),len(re.findall(r'\d',t)),t.count('\n'),l.count('\n'),bool(re.search(r'бюджет на услугу до\s*:\s*$',l,re.I)),bool(re.search(r'бюджет на услугу от\s*:\s*$',l,re.I)),bool(re.search(r'(?i)бюджет на услугу до\s*:',t)),bool(re.search(r'(?i)задача составлена',t))])
 for ll in [pn,qn,seller_nums]:
  zz=[z for z,_ in ll if z>0];xx=math.log10(1+x);rat=[math.log10(1+z)-xx for z in zz];fs.extend([min((abs(z) for z in rat),default=10),min(rat,default=10),max(rat,default=-10),sum(z>0 for z in rat),sum(z<0 for z in rat),sum(abs(z)<.001 for z in rat),sum(abs(abs(z)-3)<.03 for z in rat)])
 G.append(fs)
 if k%15000==0:print('features',k,flush=True)
G=np.array(G,np.float32);print('G',G.shape,flush=True)
ti=np.flatnonzero(train);ni=np.flatnonzero(~train);folds=list(GroupKFold(4).split(ti,y[ti],ids[ti]));L=[]
for j,(ts,an,ng,cap) in enumerate([(texts,'word',(1,2),100000),(texts2,'char',(2,5),100000)]):
 vec=TfidfVectorizer(analyzer=an,ngram_range=ng,min_df=3,max_features=cap,sublinear_tf=True,dtype=np.float32,token_pattern=r'(?u)\b\w+\b|[^\w\s]');vec.fit([ts[k] for k in ti]);X=vec.transform(ts);print('X',j,X.shape,flush=True)
 for mode in ['general','weighted','specific']:
  pr=np.zeros(len(R))
  for a,b in folds:
   aa=ti[a];bb=ti[b]
   if mode=='specific':aa=aa[service[aa]]
   weight=np.where(service[aa],5.,1.) if mode=='weighted' else None
   clf=LogisticRegression(C=5 if mode!='specific' else 3,solver='liblinear',max_iter=80,random_state=10);clf.fit(X[aa],y[aa],sample_weight=weight);pr[bb]=clf.decision_function(X[bb]);pr[ni]+=clf.decision_function(X[ni])/len(folds)
  L.append(pr);print('LR',j,mode,flush=True)
 del X
L=np.asarray(L).T.astype(np.float32);np.savez(work/'new_features.npz',G=G,L=L)
