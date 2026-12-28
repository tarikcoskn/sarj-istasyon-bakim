from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
ROOT=Path(__file__).resolve().parents[2]
FILE=ROOT/'data/raw/ev_charging_stations_data.csv'
LABELS=['Normal','Asiri_Isinma','Baglanti_Kopmasi','Guc_Dususu']
SENS=['connector_temp_c','session_interruption_rate','grid_voltage_fluctuation_pct','power_gap_pct']
BASE=SENS+['daily_usage_count','operating_hours','rated_kw','zone_code']
ZONES=['Otoyol-DC','AVM-Hizli','Sehir-Merkezi','Otopark-AC']
TREND=[s+'_change' for s in SENS]
def features(d):
    d=d.copy()
    d['rated_kw']=d.charger_type.str.extract(r'(\d+)')[0].astype(float)
    d['zone_code']=d.location_zone.map({z:i for i,z in enumerate(ZONES)}).fillna(-1)
    d[TREND]=d.groupby('station_id')[SENS].diff(2).to_numpy()
    return d

def fit():
    d=features(pd.read_csv(FILE,parse_dates=['timestamp']).sort_values(['station_id','timestamp']).reset_index(drop=True))
    dates=sorted(d.timestamp.unique())
    cutoff=dates[int(.8*len(dates))]
    train=d.timestamp<cutoff
    y=d.fault_type
    future=pd.concat([d.groupby('station_id').fault_occurred.shift(-k) for k in (1,2,3)],axis=1)
    target=future.max(axis=1,skipna=False)
    clean=y.eq('Normal') & target.notna() & d[TREND].notna().all(axis=1)
    early_train=clean & (d.timestamp+pd.Timedelta(days=3)<cutoff)
    early_test=clean & ~train
    def forest(cols,mask,t):
        return RandomForestClassifier(n_estimators=160,random_state=42,min_samples_leaf=2,class_weight='balanced_subsample',n_jobs=1).fit(d.loc[mask,cols],t[mask])
    rf=forest(BASE,train,y)
    warn=forest(BASE+TREND,early_train,target)
    iso=IsolationForest(n_estimators=100,random_state=42,contamination=.06).fit(d.loc[train & y.eq('Normal'),BASE])
    def score(actual,pred,labels):
        return dict(report=classification_report(actual,pred,labels=labels,output_dict=True,zero_division=0),matrix=confusion_matrix(actual,pred,labels=labels).tolist())
    d['prediction']=rf.predict(d[BASE])
    d['risk']=100*(1-rf.predict_proba(d[BASE])[:,list(rf.classes_).index('Normal')])
    d['anomaly']=iso.predict(d[BASE])==-1
    ok=d[TREND].notna().all(axis=1)
    d.loc[ok,'ahead']=100*warn.predict_proba(d.loc[ok,BASE+TREND])[:,1]
    metrics=dict(cutoff=str(cutoff.date()),train=int(train.sum()),test=int((~train).sum()),early_train=int(early_train.sum()),early_test=int(early_test.sum()),
        current=score(y[~train],d.prediction[~train],LABELS),
        early=score(target[early_test].astype(int),(d.ahead[early_test]>=50).astype(int),[0,1]),
        anomaly=score(d.fault_occurred[~train],d.anomaly[~train].astype(int),[0,1]))
    return d,rf,warn,iso,metrics

if __name__=='__main__':
    d,rf,warn,iso,m=fit()
    for name,model in [('rf_fault_model',rf),('early_warning',warn),('iso_anomaly_model',iso)]:
        joblib.dump(model,ROOT/f'models/{name}.joblib',compress=3)
    (ROOT/'reports/metrics.json').write_text(json.dumps(m,indent=2),encoding='utf8')
    print(m['current']['matrix'],m['early']['matrix'],m['anomaly']['matrix'])
    print(d.location_zone.unique(),d.iloc[-1].timestamp)
