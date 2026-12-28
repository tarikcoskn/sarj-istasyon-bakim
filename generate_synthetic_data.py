"""Rebuild the teaching scenario from the fixed original 90-day series."""
from pathlib import Path
import pandas as pd
import numpy as np

def generate():
    root=Path(__file__).resolve().parent/'data/raw'
    d=pd.read_csv(root/'baseline.csv').sort_values(['station_id','timestamp']).reset_index(drop=True)
    rng=np.random.default_rng(1211)
    rated=d.charger_type.str.extract(r'(\d+)')[0].astype(float)
    demand=np.round(rated*rng.uniform(.32,1.18,len(d)),2)
    expected=np.minimum(demand,rated)
    loss=np.clip(rng.normal(.038,.021,len(d)),0,.14)
    power=d.fault_type.eq('Guc_Dususu')
    loss[power]=rng.uniform(.19,.53,power.sum())
    # Include benign transients. Only modify observations, never the original event labels.
    for _,g in d.groupby('station_id'):
        for i in g.index:
            if d.at[i,'fault_type']!='Normal':
                continue
            j=next((k for k in range(i+1,min(i+4,g.index[-1]+1)) if d.at[k,'fault_type']!='Normal'),None)
            if j is not None and rng.random()<.88:
                kind=d.at[j,'fault_type']
                weight=(4-j+i)/3
            elif rng.random()<.10:
                kind=rng.choice(['Asiri_Isinma','Baglanti_Kopmasi','Guc_Dususu'])
                weight=rng.uniform(.2,.85)
            else:
                continue
            if kind=='Asiri_Isinma':
                d.at[i,'connector_temp_c']+=weight*rng.uniform(10,21)
            elif kind=='Baglanti_Kopmasi':
                d.at[i,'session_interruption_rate']+=weight*rng.uniform(.045,.125)
            else:
                loss[i]+=weight*rng.uniform(.06,.17)
                d.at[i,'grid_voltage_fluctuation_pct']+=weight*rng.uniform(.6,2.5)
    d['requested_kw']=demand
    d['expected_kw']=expected
    d['actual_kw']=(expected*(1-loss)).round(2)
    d['power_gap_pct']=(100*(1-d.actual_kw/expected)).round(2)
    d['session_success_rate']=1-d.session_interruption_rate
    d.drop(columns=['risk_score_true','maintenance_priority']).round(4).to_csv(root/'ev_charging_stations_data.csv',index=False)

if __name__=='__main__':
    generate()
