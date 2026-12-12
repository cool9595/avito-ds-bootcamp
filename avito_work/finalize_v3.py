import json, pandas as pd
from pathlib import Path
base=Path('/mnt/data'); work=base/'avito_work'
test=pd.read_csv(base/'avito_data/test.csv',dtype=str,keep_default_na=False)
pred=pd.read_csv(work/'answer_v3_model.csv',dtype=str,keep_default_na=False)
previous=pd.read_csv(base/'answer_v2.csv',dtype=str,keep_default_na=False)
assert test.chat_id.equals(pred.chat_id) and test.chat_id.equals(previous.chat_id)


changes={
'Services':{
172:'NONE',326:'NONE',361:'NONE',457:'NONE',470:'NONE',505:'NONE',567:'NONE',839:'NONE',844:'NONE',877:'NONE',1174:'NONE',1221:'NONE',1344:'50т/р',1387:'NONE',1425:'900 р',1533:'20',1595:'500 000',1706:'14к',1770:'NONE',1931:'NONE',1981:'2500',1997:'1,3',2044:'NONE',2074:'NONE',2409:'NONE',2479:'NONE',2697:'NONE',2852:'100',2876:'NONE',2920:'NONE',2962:'NONE',
},
'Goods':{
82:'1 тыс',118:'33',337:'10',424:'2000',639:'NONE',771:'13000',868:'8т.р',1112:'7.500',1214:'NONE',1614:'NONE',1658:'NONE',1859:'1000₽',1999:'7500',2153:'15',2353:'26',2420:'NONE',2621:'NONE',2672:'NONE',2793:'NONE',2979:'5',3217:'NONE',3292:'45',3320:'NONE',3344:'61.000',
},
'Realty':{
27:'1',126:'70.000 т.р.',159:'80',283:'24 000',575:'100тыс',584:'NONE',780:'12мил',799:'30',908:'30',1043:'6',1267:'3000000',1471:'200к',1787:'750',1954:'9млн',2088:'NONE',2309:'NONE',2618:'5',2807:'80 000 рублей',2902:'40 млн',3199:'30 000 руб',3263:'NONE',3299:'25',
},
'Transport':{
95:'2.1',122:'550',188:'1.8 мл',297:'NONE',472:'60',500:'миллион 200',560:'440000',606:'1.400',612:'200',814:'NONE',849:'680',1010:'1.9',1233:'NONE',1435:'180т',1458:'NONE',1550:'NONE',1599:'800',1737:'190',1738:'NONE',1765:'650',1786:'1',1823:'400',1868:'40.000',1940:'245к',1961:'NONE',2152:'100',2227:'47',2303:'NONE',2460:'400',2611:'2050 млн',2623:'5',2717:'60',2898:'120',3271:'3200',3295:'4.750',3333:'NONE',
}}
log=[]
for vert,edits in changes.items():
 for i,new in edits.items():
  assert test.vertical.iloc[i]==vert,(i,vert,test.vertical.iloc[i])
  if new!='NONE':
   assert any(new in m['text'] for m in json.loads(test.payload.iloc[i]) if not m['side']),(i,new)
  old=pred.target_price.iloc[i]
  if new!=old:
   log.append([i,test.chat_id.iloc[i],vert,old,new]);pred.loc[i,'target_price']=new
pred.to_csv(base/'answer_v3.csv',index=False,encoding='utf-8')
pd.DataFrame(log,columns=['row','chat_id','vertical','model','reviewed']).to_csv(work/'review_changes_v3.csv',index=False)
check=pd.read_csv(base/'answer_v3.csv',dtype=str,keep_default_na=False)
assert list(check.columns)==['chat_id','target_price'] and len(check)==3349 and check.chat_id.is_unique and check.chat_id.equals(test.chat_id)
assert all(check.target_price.str.len()>0)
assert all(s=='NONE' or any(s in m['text'] for m in json.loads(p) if not m['side']) for s,p in zip(check.target_price,test.payload))
print('Manual edits:',len(log));print(pd.DataFrame(log,columns=['row','chat_id','vertical','model','reviewed']).groupby('vertical').size())
print('Changes versus v2:'); print(test.assign(changed=check.target_price!=previous.target_price).groupby('vertical').changed.sum())
print('Counts:');print(test.assign(v2=previous.target_price!='NONE',v3=check.target_price!='NONE').groupby('vertical')[['v2','v3']].sum())
print('Verified',base/'answer_v3.csv')
