import pandas as pd, numpy as np
pd.set_option('display.width',200); pd.set_option('display.max_columns',30)
tr=pd.read_csv('data/train_test.csv',parse_dates=['date']); va=pd.read_csv('data/validation.csv',parse_dates=['date'])
for n,d in [('train',tr),('val',va)]:
    print(f'== {n} {d.shape} dates {d.date.min().date()}..{d.date.max().date()}')
    print(d.isna().sum()[d.isna().sum()>0])
    print(d.describe().T.round(3))
print(tr.dtypes)
print('dup load_id',tr.load_id.duplicated().sum(),'dup rows excl id',tr.drop(columns='load_id').duplicated().sum())
for c in ['pickup','delivery','equipment']:
    print(c, tr[c].nunique(), va[c].nunique(), 'val-not-in-train', set(va[c].dropna())-set(tr[c].dropna()))
print(tr.equipment.value_counts(dropna=False)); print(va.equipment.value_counts(dropna=False))
# odd values
for c in ['pickup','delivery','equipment']:
    vc=tr[c].value_counts(); print(c,'rare:',vc[vc<50].to_dict())
print('rows per month'); print(tr.date.dt.to_period('M').value_counts().sort_index()); print(va.date.dt.to_period('M').value_counts().sort_index())
tr['rpm']=tr.posted_rate/tr.distance
print(tr[['posted_rate','rpm','distance','weight','market_index','quote_signal']].quantile([0,.001,.01,.5,.99,.999,1]).round(3))
print('neg/zero rate',(tr.posted_rate<=0).sum(),'dist<=0',(tr.distance<=0).sum(),'weight<=0',(tr.weight<=0).sum())
print('pickup==delivery',(tr.pickup==tr.delivery).sum())
# coords consistency per city
g=pd.concat([tr[['pickup','pickup_lat','pickup_lon']].set_axis(['c','lat','lon'],axis=1),tr[['delivery','delivery_lat','delivery_lon']].set_axis(['c','lat','lon'],axis=1)])
s=g.groupby('c').agg(n=('lat','size'),lat_nuniq=('lat','nunique'),lon_nuniq=('lon','nunique'),lat_std=('lat','std'),lon_std=('lon','std'))
print(s.sort_values('lat_nuniq',ascending=False).head(10)); print('cities',len(s))
print('Lexington' in s.index, 'Fort Wayne' in s.index)
