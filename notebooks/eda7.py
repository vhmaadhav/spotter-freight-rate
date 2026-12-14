import pandas as pd, numpy as np, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
exec(open('notebooks/eda5.py').read().split("def ev")[0])
va=pd.read_csv('data/validation.csv',parse_dates=['date'])
daily=pd.concat([tr[['date','market_index']],va[['date','market_index']]]).groupby('date').market_index.mean()
for w in [14,30,60]:
    rm=np.log(daily).rolling(w,min_periods=5).mean()  # trailing only
    X[f'mi_rel{w}']=X.lmi_f-tr.date.map(rm).values
X['mi_day']=np.log(tr.date.map(daily).values)
exec(open('notebooks/eda5.py').read().split("def ev")[1].join(["def ev",""]) if False else "")
def ev(p,label):
    t=tr.posted_rate[tei]; c=clean[tei]; print(f'{label:40s} clean MAE {np.abs(p-t)[c].mean():6.1f} MAPE {(np.abs(p-t)/t)[c].mean():.4f}  all MAE {np.abs(p-t).mean():6.1f}')
P=dict(n_estimators=3000,learning_rate=0.03,num_leaves=63,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1)
def fit(cols,label):
    a=tri&clean; m=lgb.LGBMRegressor(**P).fit(X.loc[a,cols],y[a],eval_set=[(X.loc[tei&clean,cols],y[tei&clean])],callbacks=[lgb.early_stopping(100,verbose=False)])
    ev(np.exp(m.predict(X.loc[tei,cols])),label)
fit(base,'static+qs')
for w in [14,30,60]: fit(base+[f'mi_rel{w}'],f'+mi_rel{w}')
fit(base+['mi_rel30','mi_day'],'+mi_rel30+mi_day')
