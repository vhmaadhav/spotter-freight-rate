import pandas as pd, numpy as np, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
exec(open('notebooks/eda3.py').read().split("X=feats")[0])
X=feats(tr); y=np.log(tr.posted_rate); X['t']=(tr.date-pd.Timestamp('2025-01-01')).dt.days; X['lmi']=np.log(tr.market_index)
X['lmi_f']=X.lmi.fillna(X.groupby(tr.date).lmi.transform('mean'))
tri=(tr.date<'2025-09-01'); tei=~tri; base=['pickup_lat','pickup_lon','delivery_lat','delivery_lon','distance','weight','equip','hv','quote_signal']
def ev(p,label):
    t=tr.posted_rate[tei]; c=clean[tei]; print(f'{label:40s} clean MAE {np.abs(p-t)[c].mean():6.1f} MAPE {(np.abs(p-t)/t)[c].mean():.4f}  all MAE {np.abs(p-t).mean():6.1f}')
P=dict(n_estimators=3000,learning_rate=0.03,num_leaves=63,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1)
def fit(cols,label,**kw):
    a=tri&clean; m=lgb.LGBMRegressor(**{**P,**kw}).fit(X.loc[a,cols],y[a],eval_set=[(X.loc[tei&clean,cols],y[tei&clean])],callbacks=[lgb.early_stopping(100,verbose=False)])
    ev(np.exp(m.predict(X.loc[tei,cols])),label); return m
fit(base,'static+qs')
fit(base+['lmi_f'],'+lmi monotone',monotone_constraints=[0]*len(base)+[1])
fit(base+['lmi_f','t'],'+lmi+t monotone',monotone_constraints=[0]*len(base)+[1,0])
fit(base+['lmi_f'],'+lmi linear_tree',linear_tree=True)
# two-stage: static GBM then linear on residual with lmi (+ trend)
a=tri&clean
m=lgb.LGBMRegressor(**P).fit(X.loc[a,base],y[a],eval_set=[(X.loc[tei&clean,base],y[tei&clean])],callbacks=[lgb.early_stopping(100,verbose=False)])
from sklearn.model_selection import cross_val_predict
oof=cross_val_predict(lgb.LGBMRegressor(**{**P,'n_estimators':m.best_iteration_}),X.loc[a,base],y[a],cv=5)
r=y[a]-oof
from sklearn.linear_model import HuberRegressor
for cols in [['lmi_f'],['lmi_f','t']]:
    lr=HuberRegressor().fit(X.loc[a,cols],r); print(cols,'coef',lr.coef_.round(4),lr.intercept_.round(4))
    ev(np.exp(m.predict(X.loc[tei,base])+lr.predict(X.loc[tei,cols])),'two-stage '+'+'.join(cols))
# recent-window training: last 4 months only
a2=a&(tr.date>='2025-05-01')
m2=lgb.LGBMRegressor(**P).fit(X.loc[a2,base+['lmi_f']],y[a2],eval_set=[(X.loc[tei&clean,base+['lmi_f']],y[tei&clean])],callbacks=[lgb.early_stopping(100,verbose=False)])
ev(np.exp(m2.predict(X.loc[tei,base+['lmi_f']])),'recent May-Aug only +lmi')
