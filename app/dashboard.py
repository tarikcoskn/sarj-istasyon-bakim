from pathlib import Path
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/models'))
from train_model import fit, features, LABELS, BASE, SENS, TREND, ZONES, FILE

st.set_page_config(page_title='Şarj istasyonları • Bakım paneli',page_icon='⚡',layout='wide')
NAMES=dict(zip(LABELS,['Normal','Aşırı ısınma','Bağlantı kopması','Güç düşüşü']))
LEVELS=['Kritik','Yüksek','Orta','Düşük']
COLORS=dict(zip(LEVELS,['#c33442','#da7625','#ccab31','#158578']))
THRESHOLD=75
@st.cache_resource
def load(version):
    return fit()
data,rf,warn,iso,m=load((FILE.stat().st_mtime_ns,(ROOT/'src/models/train_model.py').stat().st_mtime_ns))
def priority(score,temp,ahead):
    if temp>=THRESHOLD or score>=70: return 'Kritik'
    if score>=45 or ahead>=50: return 'Yüksek'
    if score>=25 or ahead>=30: return 'Orta'
    return 'Düşük'

def action(kind,charger,temp,ahead,score):
    dc=charger.startswith('DC')
    if temp>=THRESHOLD or kind==LABELS[1]:
        return 'Konektör ve kablo sıcaklığını doğrula.'+(' Soğutma sistemini incele.' if dc else ' Soket temaslarını incele.')
    if kind==LABELS[2]: return 'Oturum günlüklerini, iletişim hatalarını ve soket kilidini incele.'
    if kind==LABELS[3]:
        return ('DC güç modülü ve şebeke gerilim kayıtlarını incele.' if dc else 'Faz gerilimlerini, akım sınırını ve araç içi şarj cihazı talebini karşılaştır.')
    if ahead>=50: return 'Önümüzdeki 72 saat için kontrol planla. Son üç günlük eğilimi incele.'
    if score>=45: return 'Sınıf skorları dağınık. Ölçümleri doğrula.'
    return 'Son ölçümleri izle.' if ahead>=30 or score>=25 else 'Rutin izlemeyi sürdür.'

def pct(x):
    return '—' if pd.isna(x) else f'%{x:.1f}'.replace('.',',')
def enrich(d):
    d=d.copy()
    d.loc[d.prediction!='Normal','ahead']=np.nan
    d['priority']=[priority(r.risk,r.connector_temp_c,r.ahead) for r in d.itertuples()]
    d['action']=[action(r.prediction,r.charger_type,r.connector_temp_c,r.ahead,r.risk) for r in d.itertuples()]
    d['order']=d.priority.map({n:i for i,n in enumerate(LEVELS)})
    d['rank_score']=d[['risk','ahead']].max(axis=1)
    return d.sort_values(['order','rank_score','connector_temp_c'],ascending=[True,False,False])

latest=enrich(data[data.timestamp==data.timestamp.max()])
st.title('⚡ Şarj İstasyonu Arıza ve Bakım Paneli')
st.caption(f'SENTETİK VERİ   ·   {len(latest)} ünite   ·   90 gün   ·   Son ölçüm {data.timestamp.max():%d.%m.%Y}   ·   Günlük örnekleme')
for c,(name,value) in zip(st.columns(4),[('Kritik öncelik',sum(latest.priority=='Kritik')),('Yüksek öncelik',sum(latest.priority=='Yüksek')),('72 saatlik erken uyarı',sum(latest.ahead>=50)),('Anomali',int(latest.anomaly.sum()))]):
    c.metric(name,value,border=True)
st.caption('Mevcut arıza skoru normal dışı sınıfların toplamıdır. 72 saatlik skor yalnızca modelin normal gördüğü ünitelerde hesaplanan yeni arıza göstergesidir. Skorlar saha olasılığı olarak kalibre edilmemiştir.')
t1,t2,t3,t4=st.tabs(['Uyarılar ve sağlık listesi','Bakım öncelikleri','İstasyon geçmişi','Canlı simülasyon ve metrikler'])
def table(d,plan=False):
    out=pd.DataFrame({'İstasyon':d.station_id,'Öncelik':d.priority,'Durum':d.prediction.map(NAMES),'Mevcut skor':d.risk.map(pct),'72 saat':d.ahead.map(pct),'Tip':d.charger_type,'Bölge':d.location_zone})
    if plan:
        out['Önerilen kontrol']=d.action
    else:
        out['Anomali']=d.anomaly.map({True:'Var',False:'Yok'})
        out['Sıcaklık (°C)']=d.connector_temp_c.round(1)
        out['Kesinti (%)']=(100*d.session_interruption_rate).round(1)
        out['Gerilim dalgalanması (%)']=d.grid_voltage_fluctuation_pct.round(1)
        out['Güç sapması (%)']=d.power_gap_pct
    out=out.reset_index(drop=True)
    out.index+=1
    out.index.name='Sıra'
    st.dataframe(out,hide_index=not plan,width='stretch' )
with t1:
    st.subheader('Öncelikli kontroller')
    cards=latest[latest.order<=1]
    if cards.empty: st.success('Öncelikli kontrol bekleyen ünite yok.')
    cols=st.columns(3)
    for i,r in enumerate(cards.itertuples()):
        with cols[i%3]:
            with st.container(border=True):
                st.markdown(f"**{r.station_id}** · :{'red' if r.order==0 else 'orange'}[**{r.priority}**] · {r.charger_type}")
                st.write(f'{NAMES[r.prediction]} · Mevcut {pct(r.risk)} · 72 sa. {pct(r.ahead)}')
                st.caption(f'{r.connector_temp_c:.1f} °C · Kesinti {pct(r.session_interruption_rate*100)} · Güç sapması {pct(r.power_gap_pct)}')
                st.write(r.action)
    st.subheader('Filo sağlık listesi')
    zones=st.multiselect('Bölgeye göre filtrele',ZONES,placeholder='Tüm bölgeler')
    table(latest[latest.location_zone.isin(zones)] if zones else latest)
with t2:
    st.subheader('Bakım sırası')
    st.caption('Önce öncelik sınıfı, sonra iki skorun büyüğü, eşitlikte sıcaklık kullanılır. Grafikte ilk 15 ünite gösterilir.')
    fig=px.bar(latest.head(15),x='station_id',y='rank_score',color='priority',color_discrete_map=COLORS,labels={'station_id':'İstasyon','rank_score':'En yüksek skor (%)','priority':'Öncelik'},range_y=[0,105])
    fig.update_xaxes(categoryorder='array',categoryarray=latest.station_id.head(15).tolist())
    st.plotly_chart(fig,width='stretch' )
    table(latest,True)
    st.info('Simülasyon kuralları • Kritik ≥ 75 °C veya mevcut skor ≥ %70. Yüksek ≥ %45 mevcut veya ≥ %50 erken uyarı. Orta ≥ %25 mevcut veya ≥ %30 erken uyarı. Diğerleri düşük. Bu eşikler eğitim senaryosuna özgüdür.')
with t3:
    station=st.selectbox('İstasyon',sorted(latest.station_id))
    h=data[data.station_id==station].copy()
    h['Tarih']=h.timestamp
    h['Sıcaklık (°C)']=h.connector_temp_c
    h['Kesinti (%)']=100*h.session_interruption_rate
    h['Gerilim dalgalanması (%)']=h.grid_voltage_fluctuation_pct
    h['Güç sapması (%)']=h.power_gap_pct
    a,b=st.columns(2)
    f=px.line(h,x='Tarih',y='Sıcaklık (°C)')
    f.add_hline(y=THRESHOLD,line_dash='dash',line_color='red',annotation_text='75 °C')
    a.plotly_chart(f,width='stretch' )
    b.plotly_chart(px.line(h,x='Tarih',y=['Kesinti (%)','Gerilim dalgalanması (%)','Güç sapması (%)'],labels={'value':'Yüzde','variable':'Ölçüm'}),width='stretch' )
    st.subheader('Erken uyarı ve gerçekleşen arızalar')
    h['72 saatlik skor']=h.ahead.where(h.prediction=='Normal')
    f=px.line(h,x='Tarih',y='72 saatlik skor',range_y=[-5,110])
    f.add_hline(y=50,line_dash='dot',annotation_text='%50 uyarı')
    faults=h[h.fault_occurred==1].copy()
    faults['Arıza']=faults.fault_type.map(NAMES)
    f.add_scatter(x=faults.timestamp,y=[102]*len(faults),mode='markers',name='Arızalı gün',text=faults['Arıza'],marker_color='#c33442')
    f.add_vline(x=pd.Timestamp(m['cutoff']).timestamp()*1000,line_dash='dash')
    st.plotly_chart(f,width='stretch' )
    st.caption('Dikey çizgi test döneminin başlangıcıdır. Öncesi eğitim dönemidir. İlk iki gün ve arıza sınıflandırılan günlerde erken uyarı gösterilmez.')
    faults['Tarih']=faults.timestamp.dt.strftime('%d.%m.%Y')
    st.dataframe(faults[['Tarih','Arıza','Sıcaklık (°C)','Kesinti (%)','Gerilim dalgalanması (%)','Güç sapması (%)']].iloc[::-1],hide_index=True,width='stretch' )

with t4:
    st.subheader('Sensör simülasyonu')
    st.caption('Senaryolar yalnızca aşağıdaki deneyi değiştirir. Üstteki filo özeti kayıtlı son güne aittir.')
    keys=['temp','cut','grid','use','hours','demand','output','before','oldcut','oldgrid','oldgap']
    presets={
        'Normal':[52.,4.,2.5,18,8000,120.,116.,51.,4.,2.4,4.],
        'Aşırı ısınma':[89.,7.,2.6,24,12000,120.,115.,65.,5.,2.5,4.],
        'Bağlantı kopması':[53.,32.,2.8,20,10000,120.,115.,51.,10.,2.3,3.],
        'Güç düşüşü':[57.,7.,8.,22,13000,120.,58.,55.,4.,4.,9.],
        'Erken uyarı':[53.,5.,4.5,19,9000,120.,101.,51.,4.,1.8,2.]}
    def scenario(name):
        st.session_state.update(dict(zip(keys,presets[name])))
        st.session_state.update(unit='DC-180kW',zone=ZONES[0])
    if 'temp' not in st.session_state: scenario('Normal')
    for c,name in zip(st.columns(5),presets):
        c.button(name,on_click=scenario,args=(name,),width='stretch' )
    a,b,c=st.columns(3)
    unit=a.selectbox('Ünite tipi',['DC-180kW','DC-120kW','DC-60kW','AC-22kW'],key='unit')
    zone=a.selectbox('Bölge',ZONES,key='zone')
    usage=a.slider('Günlük kullanım',1,45,key='use')
    hours=a.slider('Çalışma süresi (saat)',500,22000,step=100,key='hours')
    temp=b.slider('Konektör sıcaklığı (°C)',20.,100.,step=.5,key='temp')
    cut=b.slider('Oturum kesintisi (%)',0.,60.,step=.5,key='cut')
    grid=b.slider('Gerilim dalgalanması (%)',.5,15.,step=.1,key='grid')
    demand=c.number_input('Araç talebi (kW)',1.,350.,step=1.,key='demand')
    expected=min(float(unit.split('-')[1][:-2]),demand)
    if st.session_state.output>expected: st.session_state.output=expected
    actual=c.number_input('Gerçekleşen güç (kW)',0.,expected,step=.5,key='output')
    gap=100*(1-actual/expected)
    c.metric('Güç sapması',pct(gap))
    c.caption(f'Beklenen güç {expected:g} kW · Talep ve ünite sınırının küçüğü')
    with st.expander('Üç günlük eğilim • İki gün önceki ölçümleri düzenle'):
        st.caption('Değişim, bugünkü değer ile iki gün önceki değer arasındaki farktır.')
        x,y,z,w=st.columns(4)
        old=[x.number_input('Sıcaklık (°C)',20.,100.,key='before'),y.number_input('Kesinti (%)',0.,60.,key='oldcut')/100,z.number_input('Dalgalanma (%)',.5,15.,key='oldgrid'),w.number_input('Sapma (%)',0.,100.,key='oldgap')]
    sim=features(pd.DataFrame([dict(station_id='demo',charger_type=unit,location_zone=zone,daily_usage_count=usage,operating_hours=hours,**dict(zip(SENS,[temp,cut/100,grid,gap])))]))
    sim[TREND]=sim[SENS].to_numpy()-np.array(old)
    probs=dict(zip(rf.classes_,rf.predict_proba(sim[BASE])[0]))
    pred=max(probs,key=probs.get)
    risk=100*(1-probs['Normal'])
    ahead=100*warn.predict_proba(sim[BASE+TREND])[0,1] if pred=='Normal' else np.nan
    level=priority(risk,temp,ahead)
    for col,(k,v) in zip(st.columns(4),[('Mevcut durum',NAMES[pred]),('Mevcut arıza skoru',pct(risk)),('72 saatlik skor',pct(ahead)),('Anomali','Var' if iso.predict(sim[BASE])[0]<0 else 'Yok')]):
        col.metric(k,v)
    [st.error,st.warning,st.info,st.success][LEVELS.index(level)](f'**{level} öncelik** · '+action(pred,unit,temp,ahead,risk))
    if pred!='Normal': st.caption('Mevcut arıza görüldüğü için yeni arıza skoru gösterilmiyor.')
    dist=pd.DataFrame({'Durum':[NAMES[k] for k in LABELS],'Model skoru (%)':[100*probs[k] for k in LABELS]})
    chart=px.bar(dist,x='Model skoru (%)',y='Durum',orientation='h',text_auto='.1f',range_x=[0,110],height=235)
    chart.update_layout(margin=dict(t=10,b=5),yaxis_title=None)
    st.plotly_chart(chart,width='stretch' )
    st.divider()
    st.subheader('Test sonuçları')
    st.caption(f"İlk 72 gün eğitim, son 18 gün test · Test başlangıcı {m['cutoff']} · Sonuçlar yalnızca sentetik veriye aittir.")
    for title,key,labels in [('Mevcut durum • Random Forest','current',list(NAMES.values())),('72 saat içinde yeni arıza • Random Forest','early',['Arıza yok','Yeni arıza']),('Anomali • Isolation Forest','anomaly',['Normal','Anomali'])]:
        st.markdown('#### '+title)
        mat=np.array(m[key]['matrix'])
        if key=='early':
            st.write(f'{mat[1].sum()} pozitif günün {mat[1,1]} tanesi yakalandı. {mat[1,0]} gün kaçırıldı, {mat[0,1]} yanlış alarm verildi.')
            st.caption('Yalnızca o gün arızasız, geçmişi ve üç günlük takip süresi tam olan kayıtlar. Aynı olay birden çok pozitif güne karşılık gelebilir. Alarm eşiği %50.')
        if key=='anomaly': st.caption('Anomali işaretleri, karşılaştırma amacıyla kayıtlı arızalarla eşleştirildi.')
        rep=m[key]['report']
        row=rep['macro avg' if key=='current' else '1']
        for col,(k,v) in zip(st.columns(4),[('Doğruluk',rep['accuracy']),('Kesinlik',row['precision']),('Duyarlılık',row['recall']),('F1',row['f1-score'])]):
            col.metric(k,pct(v*100))
        with st.expander('Karışıklık matrisi • '+title):
            st.caption('Satırlar gerçek durum, sütunlar tahmin. Doğruluk dışındaki ölçüler çok sınıflı modelde makro ortalama, diğerlerinde pozitif sınıf içindir.')
            st.table(pd.DataFrame(mat,index=labels,columns=labels))
    imp=pd.DataFrame({'Girdi':['Sıcaklık','Kesinti','Gerilim dalgalanması','Güç sapması','Kullanım','Çalışma süresi','Anma gücü','Bölge'],'Önem':rf.feature_importances_}).nlargest(7,'Önem')
    st.plotly_chart(px.bar(imp,x='Önem',y='Girdi',orientation='h',title='Mevcut durum modelinde en etkili 7 girdi').update_yaxes(autorange='reversed'),width='stretch' )
