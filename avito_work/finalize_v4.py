import json
from pathlib import Path
import pandas as pd
b=Path('/mnt/data'); w=b/'avito_work'
test=pd.read_csv(b/'avito_data/test.csv',dtype=str,keep_default_na=False)
old=pd.read_csv(b/'answer_v3.csv',dtype=str,keep_default_na=False)
assert test.chat_id.equals(old.chat_id)



changes={
 142:('64800','Buyer reports agreed purchase price with another vendor'),
 525:('2000','Offer for one phone, confirmed in reply'),
 709:('27','Later higher offer after 25 thousand'),
 887:('4','Explicit reply to budget question'),
 944:('24','Explicit price proposal: тысячи за 24'),
 1163:('5м.5т','Explicit available budget'),
 1184:('27','Explicit acceptable monthly rent'),
 2091:('70','Willing to pay slightly over 70'),
 2419:('NONE','Amount is a discount, not purchase price'),
 2095:('35000','Extract base price without separate utilities'),
 164:('сто','Explicit offer in words'),
 805:('сто тысяч','Explicit offer in words'),
 654:('38','Later higher offer explicitly marked край'),
 1360:('450 00 рублей','Explicit offer with original unusual spacing'),
 1941:('1400','Buyer explicitly considers the stated price range'),
 2437:('140','Full purchase price upper bound, not monthly installment'),
 2517:('4.20','Explicit price proposed with truck body'),
 2133:('NONE','Historical purchase price of exchange vehicle'),
 49:('NONE','Confirmation of advertised price, no stated willingness'),
 521:('NONE','Market appraisal, buyer proposes unspecified midpoint'),
 2314:('NONE','Initial payment only, total unspecified'),
 3305:('NONE','Initial payment only, total unspecified'),
 2359:('30','Higher total price offer including bringing vehicle'),
 3250:("1'500'000",'Explicit minimum price in response to buyback company'),
 785:('NONE','Previous advertising campaign expenditure, not proposed fee'),
 808:('NONE','Loan principal rather than service price'),
 1852:('180 тыс','User selling car to buyback service; explicit desired price'),
 2962:('39','Accepted alternative offer, already paid deposit'),
 363:('16 тыс.','Buyer explicitly accepts price and confirms booking'),
 2937:('15000','Buyer proposes price before provider quotes a different one'),
}

out=old.copy(); log=[]
for i,(q,why) in changes.items():
 assert q=='NONE' or any(q in m['text'] for m in json.loads(test.payload[i]) if not m['side']),(i,q)
 if q!=old.target_price[i]:
  log.append((i,test.chat_id[i],test.vertical[i],old.target_price[i],q,why))
  out.at[i,'target_price']=q
path=b/'answer_v4.csv';out.to_csv(path,index=False,encoding='utf-8')
check=pd.read_csv(path,dtype=str,keep_default_na=False)
assert list(check.columns)==['chat_id','target_price']
assert len(check)==3349 and check.chat_id.is_unique and check.chat_id.equals(test.chat_id)
assert check.target_price.str.len().gt(0).all()
assert all(q=='NONE' or any(q in m['text'] for m in json.loads(pl) if not m['side']) for q,pl in zip(check.target_price,test.payload))
assert all(q==q.strip() for q in check.target_price)
log=pd.DataFrame(log,columns=['row','chat_id','vertical','old','new','reason']);log.to_csv(w/'review_changes_v4.csv',index=False,encoding='utf-8')
print('Changes',len(log)); print(log.groupby('vertical').size());print('Output',path,path.stat().st_size);print('Verified all 3349 rows')
