import pandas as pd, numpy as np, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
exec(open('notebooks/eda3.py').read().split("base=[")[0].split("X=feats")[0])
X=feats(tr); y=np.log(tr.posted_rate)
from sklearn.model_selection import KFold
base=['pickup_lat','pickup_lon','delivery_lat','delivery_lon','distance','weight','equip','hv']
# OOF residuals of static model (random KFold, to isolate effects)
oof=np.zeros(len(tr))
for a,b in KFold(5,shuffle=True,random_state=0).split(tr):
    a=a[clean.values[a]]
    m=lgb.LGBMRegressor(n_estimators=400,learning_rate=0.05,num_leaves=63,verbose=-1).fit(X.iloc[a][base],y.iloc[a]); oof[b]=m.predict(X.iloc[b][base])
tr['res']=y-oof; c=tr[clean]
print('overall spearman res~mi',c.res.corr(c.market_index,'spearman').round(3),' res~qs',c.res.corr(c.quote_signal,'spearman').round(3))
mo=c.date.dt.month
print(pd.DataFrame({'res_mean':c.groupby(mo).res.mean(),'corr_mi':c.groupby(mo).apply(lambda g:g.res.corr(g.market_index)),'corr_qs':c.groupby(mo).apply(lambda g:g.res.corr(g.quote_signal)),'mi':c.groupby(mo).market_index.mean()}).round(3))
# slope of res on log(mi) and qs
for col in ['market_index','quote_signal']:
    xx=np.log(c[col]) if col=='market_index' else c[col]
    print(col,'slope',np.polyfit(xx.fillna(xx.mean()),c.res,1).round(4))
# daily level: mean res per date vs mean mi per date
d=c.groupby('date').agg(res=('res','mean'),mi=('market_index','mean'),qs=('quote_signal','mean'))
print('daily corr res~mi',d.res.corr(d.mi).round(3),'res~qs',d.res.corr(d.qs).round(3))
print('daily res rolling (weekly) by month quantiles'); print(d.res.rolling(7).mean().groupby(d.index.month).agg(['min','max']).round(3).T)
# within-date deviation of mi
c=c.assign(mi_dev=c.market_index-c.groupby('date').market_index.transform('mean'), qs_dev=c.quote_signal-c.groupby('date').quote_signal.transform('mean'))
print('within-date corr res~mi_dev',c.res.corr(c.mi_dev).round(3),' res~qs_dev',c.res.corr(c.qs_dev).round(3))
# quote_signal by equipment / relation to rpm
print(c.groupby('equipment').apply(lambda g:g.res.corr(g.quote_signal)).round(3))
print('qs vs distance bucket', c.groupby(pd.cut(c.distance,[0,300,800,1500,4000]),observed=True).apply(lambda g:g.res.corr(g.quote_signal)).round(3).to_dict())
# missing market_index rows: date pattern?
print('mi missing by month', tr[tr.market_index.isna()].date.dt.month.value_counts().sort_index().to_dict())
# region structure of mi: per pickup on a date
p=tr.groupby(['date','pickup']).market_index.std().mean(); print('mi std within date+pickup',round(p,4))
print('mi std within date+pickup+equip', tr.groupby(['date','pickup','equipment']).market_index.std().mean().round(4))
print('mi std within date+delivery', tr.groupby(['date','delivery']).market_index.std().mean().round(4))
