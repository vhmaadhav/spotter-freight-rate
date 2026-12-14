import pandas as pd, numpy as np
pd.set_option('display.width',200); pd.set_option('display.max_columns',30)
tr=pd.read_csv('data/train_test.csv',parse_dates=['date']); va=pd.read_csv('data/validation.csv',parse_dates=['date'])
tr['rpm']=tr.posted_rate/tr.distance
print('corr with rpm / log rate'); tr['lr']=np.log(tr.posted_rate)
print(tr[['rpm','lr','distance','weight','market_index','quote_signal']].corr(method='spearman').round(3))
# is market_index per-date? per date+equipment?
for keys in [['date'],['date','equipment'],['date','pickup']]:
    print(keys, 'mean nunique market_index', tr.groupby(keys).market_index.nunique().mean().round(2), 'std within', tr.groupby(keys).market_index.std().mean().round(4))
print('quote_signal within-date std',tr.groupby('date').quote_signal.std().mean().round(4))
m=tr.groupby(tr.date.dt.to_period('M')).agg(mi=('market_index','mean'),qs=('quote_signal','mean'),rpm=('rpm','median'),rate=('posted_rate','median'))
mv=va.groupby(va.date.dt.to_period('M')).agg(mi=('market_index','mean'),qs=('quote_signal','mean'))
print(pd.concat([m,mv]).round(3))
print('dow rpm median'); print(tr.groupby(tr.date.dt.dayofweek).rpm.median().round(3).to_dict(), tr.date.dt.dayofweek.value_counts().sort_index().to_dict())
print('by equipment'); print(tr.groupby('equipment').agg(rpm=('rpm','median'),w=('weight','median'),d=('distance','median')).round(2))
# distance bucket rpm
tr['db']=pd.cut(tr.distance,[0,150,300,500,800,1200,1800,2500,4000])
print(tr.groupby('db',observed=True).rpm.describe(percentiles=[.01,.5,.99]).round(2))
# outliers: rpm far from lane-equip median
tr['lane']=tr.pickup+'>'+tr.delivery
med=tr.groupby(['lane','equipment']).rpm.transform('median'); r=tr.rpm/med
print('ratio to lane-equip median quantiles', r.quantile([.001,.005,.01,.5,.99,.995,.999]).round(2).to_dict())
print('ratio>3:',(r>3).sum(),' ratio<0.33:',(r<1/3).sum())
print(tr.loc[r>3,['lane','equipment','distance','posted_rate','rpm','quote_signal','market_index','date']].head(8))
print(tr.loc[r<1/3,['lane','equipment','distance','posted_rate','rpm','quote_signal','market_index','date']].head(8))
print('ratio of ~10x / ~0.1x', ((r>8)&(r<12)).sum(), ((r>0.08)&(r<0.12)).sum(), 'ratio~100', ((r>80)&(r<120)).sum())
# distance vs haversine
def hv(a,b,c,d):
    a,b,c,d=map(np.radians,[a,b,c,d]); x=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2; return 3958.8*2*np.arcsin(np.sqrt(x))
tr['hv']=hv(tr.pickup_lat,tr.pickup_lon,tr.delivery_lat,tr.delivery_lon)
print('distance/haversine', (tr.distance/tr.hv).describe().round(3).to_dict())
print('distance nunique per lane', tr.groupby('lane').distance.nunique().describe().round(2).to_dict())
print('lane distance std', tr.groupby('lane').distance.std().describe().round(2).to_dict())
print('lanes',tr.lane.nunique(),'val lanes',(va.pickup+'>'+va.delivery).nunique(),'val lanes unseen', (~(va.pickup+'>'+va.delivery).isin(tr.lane)).mean().round(3))
print('val rows touching unseen city', (~va.pickup.isin(tr.pickup)|~va.delivery.isin(tr.delivery)).mean().round(3))
print('Lex->FW', tr[(tr.pickup=='Lexington')&(tr.delivery=='Fort Wayne')][['distance','equipment','posted_rate','date']].describe(include='all').round(1))
print('weight: neg',(tr.weight<0).sum(),'==47500',(tr.weight==47500).sum(),'==-47500',(tr.weight==-47500).sum(), 'abs>45000',(tr.weight.abs()>45000).sum())
print('weight rounded', (tr.weight%100==0).mean().round(3))
print('neg-weight rpm vs others', tr[tr.weight<0].rpm.median(), tr[tr.weight>0].rpm.median())
print('val unseen cities coords'); 
for c in ['Chicago','Charlotte','Laredo','San Diego']:
    x=va[va.pickup==c][['pickup_lat','pickup_lon']].drop_duplicates(); print(c, x.values.tolist()[:3])
