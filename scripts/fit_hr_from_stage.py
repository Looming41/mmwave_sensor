"""
수면 중 심박 보정(수준 + 변화 추적). 7밤 밴드 심박(5분)에 대해 한 밤 빼기로 비교:
  상수(밴드 평균) MAE 3.98 상관 0 | 레이더 심박 릿지 MAE 4.00 상관 -0.07 | 시간+단계확률 MAE 3.80, ±5 70%, 밤 안 상관 +0.37(7밤 중 6밤 양수)
  레이더 전체 특징 릿지 MAE 4.12 상관 +0.32 / 3밤 시간+단계+WiFi 상관 +0.42(3밤뿐이라 미채택)
채택: 밤 경과 시간 + 3단계 모델의 Deep(20에폭 평활)/REM 확률 -> 릿지. models/hr_from_stage_v1.joblib
  계수: 분당 -0.014 BPM(8시간 약 -7), Deep 확률 1당 -31 BPM, 절편 78.
주의: 센서 내장 심박이 밴드와 상관이 없어(7밤 평균 -0.01), 맥박을 직접 재는 값이 아니라 수면 생리(밤이 갈수록, 깊은 잠에서 심박이 내려감)를
  센서로 추정한 단계 확률에 실어 만든 추정치다.
사용법: python3 scripts/fit_hr_from_stage.py
"""
import sys, os, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/mingooj0401/mmwave-elderly-care/scripts'); os.chdir('/home/mingooj0401/mmwave-elderly-care')
import numpy as np, pandas as pd, joblib
import predict_stage_from_sensor as P, fit_three_stage as T, rem_phase_features as R, stage_opt_lib as L
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
N=['M01_night1','M01_night2','M01_night4','M01_night5','M01_night6','M01_night7','M01_night8']
PH=R.load_phase(); B=joblib.load('models/sensor_deep_detector_v3.joblib') if os.path.exists('models/sensor_deep_detector_v3.joblib') else None
import fit_deep_detector_v3 as V
D={}
for s in N:
    ep,_=P.table_from_mm(s,None,None)
    mm=pd.read_csv(f'data/own/{s}/mmwave.csv',on_bad_lines='skip')
    for c in ('heart_rate','breath_rate','presence','distance_cm'): mm[c]=pd.to_numeric(mm[c],errors='coerce')
    tm=mm.t_pc.values; h=mm.heart_rate.values; pr=mm.presence.values
    def win(sec,q):
        o=[]
        for c in ep.t.values:
            a,b=np.searchsorted(tm,c-sec/2),np.searchsorted(tm,c+sec/2); x=h[a:b][(h[a:b]>0)&(pr[a:b]==1)]
            o.append(np.quantile(x,q) if len(x)>=10 else np.nan)
        return np.array(o)
    X=pd.DataFrame({'r_med5':win(300,.5),'r_p10_5':win(300,.1),'r_med30':win(1800,.5),'r_p10_30':win(1800,.1),'r_med60':win(3600,.5)})
    X['r_rr']=ep.rr.values; X['pres']=ep.pres.values; X['hv']=ep.hv.values; X['dmed']=ep.dmed.values; X['dstd']=ep.dstd.values
    X['min_since']=ep.min_since.values
    # 그 밤 레이더 심박 수준(밤 전체 중앙값) - 수준 보정용
    X['r_night_med']=np.nanmedian(X.r_med5); X['r_dev']=X.r_med30-X.r_night_med
    # 단계 확률(그 밤을 학습에 안 쓴 3단계 모델이 있으면 그걸로, 아니면 현재)
    mp={'M01_night6':'sensor_three_stage_v1_3night.joblib','M01_night7':'sensor_three_stage_v1_4night.joblib'}.get(s,'sensor_three_stage_v1.joblib')
    _,pdp,prem=T.predict_three(joblib.load('models/'+mp),ep,R.feats_at(ep.t.values,PH))
    X['p_deep']=pd.Series(pdp).rolling(20,min_periods=1,center=True).mean().values; X['p_rem']=prem
    wf=f'data/own/{s}/wifi_feats.csv'
    if os.path.exists(wf):
        Wd=pd.read_csv(wf)
        if len(Wd)==len(ep):
            for c in ('h_pow','b_pow','var','rssi_m','pc1'): X['w_'+c]=Wd[c].rolling(20,min_periods=1,center=True).mean().values
    bh=pd.read_csv(f'data/own/{s}/ref/band_hr_digitized.csv'); y=np.interp(ep.t.values,bh.t,bh.hr,left=np.nan,right=np.nan)
    D[s]=(X,y,ep.t.values)
def ev(cols,model,nights,name):
    maes=[];cors=[];w5=[]
    for te in nights:
        tr=[s for s in nights if s!=te]
        Xtr=pd.concat([D[s][0][cols] for s in tr]); ytr=np.concatenate([D[s][1] for s in tr]); m=~np.isnan(ytr)
        med=Xtr.median()
        if model=='const': p=np.full(len(D[te][1]),np.nanmean(ytr))
        else:
            mdl=Ridge(alpha=10) if model=='ridge' else HistGradientBoostingRegressor(max_iter=200,learning_rate=0.04,max_depth=3,min_samples_leaf=50,random_state=0)
            if model=='ridge':
                mu,sd=Xtr.fillna(med).mean(),Xtr.fillna(med).std()+1e-9
                mdl.fit(((Xtr.fillna(med)-mu)/sd)[m],ytr[m]); p=mdl.predict((D[te][0][cols].fillna(med)-mu)/sd)
            else: mdl.fit(Xtr[m],ytr[m]); p=mdl.predict(D[te][0][cols])
        y=D[te][1]; t=D[te][2]; k=~np.isnan(y)
        g=pd.DataFrame({'p':p[k],'y':y[k],'b':((t[k]-t[k][0])//300).astype(int)}).groupby('b').mean()
        maes.append(np.abs(g.p-g.y).mean()); w5.append((np.abs(g.p-g.y)<=5).mean()); cors.append(g.p.corr(g.y) if g.p.std()>1e-6 else 0)
    print(f"{name:<34} MAE {np.mean(maes):.2f} ±5 {np.mean(w5)*100:.0f}% 밤안 상관 {np.nanmean(cors):+.2f} | 밤별 상관 {np.round(cors,2)}",flush=True)
R_=['r_med5','r_p10_5','r_med30','r_p10_30','r_med60','r_night_med','r_dev']
ctx=['min_since','p_deep','p_rem','r_rr','pres','hv','dstd']
Wc=['w_h_pow','w_b_pow','w_var','w_rssi_m','w_pc1']
print('== 7밤 (레이더) ==')
ev(['r_med5'],'const',N,'상수(밴드 평균)')
ev(['r_med5'],'ridge',N,'레이더 심박만 릿지')
ev(['min_since','p_deep','p_rem'],'ridge',N,'시간+단계확률만(센서심박X)')
ev(R_+ctx,'ridge',N,'레이더 전체 릿지')
ev(R_+ctx,'gbm',N,'레이더 전체 GBM')
W3=['M01_night6','M01_night7','M01_night8']
print('== 3밤 (레이더+WiFi) ==')
ev(['r_med5'],'const',W3,'상수')
ev(R_+ctx,'ridge',W3,'레이더 전체 릿지')
ev(R_+ctx+Wc,'ridge',W3,'레이더+WiFi 릿지')
ev(['min_since','p_deep','p_rem']+Wc,'ridge',W3,'시간+단계+WiFi')
cols=['min_since','p_deep','p_rem']
X=pd.concat([D[s][0][cols] for s in N]); y=np.concatenate([D[s][1] for s in N]); m=~np.isnan(y)
mu,sd=X.mean(),X.std()+1e-9
mdl=Ridge(alpha=10).fit(((X-mu)/sd)[m],y[m])
joblib.dump({'model':mdl,'cols':cols,'mu':mu.values,'sd':sd.values,'p_deep_smooth':20,
             'note':'수면 중 심박 추정(밤 경과 시간+3단계 모델 Deep/REM 확률). 7밤 한 밤 빼기 MAE 3.8, ±5 70%, 밤 안 상관 +0.37. 맥박을 직접 잰 값 아님'},'models/hr_from_stage_v1.joblib')
print('계수',dict(zip(cols,np.round(mdl.coef_/sd.values,4))),'절편',round(mdl.intercept_-np.sum(mdl.coef_*mu.values/sd.values),1))
