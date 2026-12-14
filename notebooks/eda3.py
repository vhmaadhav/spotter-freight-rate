import pandas as pd, numpy as np, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
tr=pd.read_csv('data/train_test.csv',parse_dates=['date'])
def hv(a,b,c,d):
    a,b,c,d=map(np.radians,[a,b,c,d]); x=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2; return 3958.8*2*np.arcsin(np.sqrt(x))
def feats(d):
    X=pd.DataFrame(index=d.index)
    for c in ['pickup_lat','pickup_lon','delivery_lat','delivery_lon','distance','market_index','quote_signal']: X[c]=d[c]
    X['weight']=d.weight.abs(); X['equip']=d.equipment.astype('category')
    X['doy']=d.date.dt.dayofyear; X['dow']=d.date.dt.day_of_week; X['month']=d.date.dt.month
    X['hv']=hv(d.pickup_lat,d.pickup_lon,d.delivery_lat,d.delivery_lon)
    return X
tr['rpm']=tr.posted_rate/tr.distance
lane_med=tr.groupby([tr.pickup,tr.delivery,tr.equipment]).rpm.transform('median')
clean=(tr.rpm/lane_med).between(0.5,2)
print('kept',clean.mean().round(4))
X=feats(tr); y=np.log(tr.posted_rate)
tri=(tr.date<'2025-09-01'); tei=~tri
def run(cols,label,mask=clean):
    m=lgb.LGBMRegressor(n_estimators=2000,learning_rate=0.03,num_leaves=63,min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1)
    a=tri&mask; m.fit(X.loc[a,cols],y[a],eval_set=[(X.loc[tei&clean,cols],y[tei&clean])],callbacks=[lgb.early_stopping(100,verbose=False)])
    p=np.exp(m.predict(X.loc[tei,cols])); t=tr.posted_rate[tei]
    c=clean[tei]
    mae=np.abs(p-t).mean(); mape=(np.abs(p-t)/t).mean(); maec=np.abs(p-t)[c].mean(); mapec=(np.abs(p-t)/t)[c].mean()
    print(f'{label:35s} MAE {mae:7.1f} MAPE {mape:.4f} | clean MAE {maec:6.1f} MAPE {mapec:.4f} it {m.best_iteration_}')
    return m
base=['pickup_lat','pickup_lon','delivery_lat','delivery_lon','distance','weight','equip','hv']
m=run(base+['market_index','quote_signal','doy','dow'],'all')
print(dict(sorted(zip(m.feature_name_,m.booster_.feature_importance('gain').round(0)),key=lambda x:-x[1])))
run(base+['market_index','quote_signal','doy','dow'],'all, no outlier filter',mask=pd.Series(True,index=tr.index))
run(base,'static only')
run(base+['market_index'],'+market_index')
run(base+['quote_signal'],'+quote_signal')
run(base+['market_index','quote_signal'],'+both')
run(base+['doy','dow'],'+date only')
run(base+['market_index','quote_signal','dow'],'+both+dow (no doy)')
# naive baselines
t=tr.posted_rate[tei]; g=tr[tri&clean].groupby('equipment').rpm.median(); p=tr.distance[tei]*tr.equipment[tei].map(g)
print('naive equip rpm*dist MAE',np.abs(p-t).mean().round(1))
