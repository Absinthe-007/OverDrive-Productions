"""Game model: winner, projected score, spread, total. Every past prediction is walk-forward (trained only on earlier games)."""
import warnings;warnings.filterwarnings('ignore')
from common import *
from collections import defaultdict,deque
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
NBAC=dict(ATL=(33.76,-84.4),BOS=(42.37,-71.06),BKN=(40.68,-73.97),CHA=(35.23,-80.84),CHI=(41.88,-87.67),CLE=(41.5,-81.69),DAL=(32.79,-96.81),DEN=(39.75,-105.01),DET=(42.34,-83.06),GS=(37.77,-122.39),HOU=(29.75,-95.36),IND=(39.76,-86.16),LAC=(33.94,-118.34),LAL=(34.04,-118.27),MEM=(35.14,-90.05),MIA=(25.78,-80.19),MIL=(43.05,-87.92),MIN=(44.98,-93.28),NO=(29.95,-90.08),NY=(40.75,-73.99),OKC=(35.46,-97.52),ORL=(28.54,-81.38),PHI=(39.9,-75.17),PHX=(33.45,-112.07),POR=(45.53,-122.67),SAC=(38.58,-121.5),SA=(29.43,-98.44),TOR=(43.64,-79.38),UTAH=(40.77,-111.9),WSH=(38.9,-77.02))
NFLC=dict(ARI=(33.53,-112.26),ATL=(33.76,-84.4),BAL=(39.28,-76.62),BUF=(42.77,-78.79),CAR=(35.23,-80.85),CHI=(41.86,-87.62),CIN=(39.1,-84.52),CLE=(41.51,-81.7),DAL=(32.75,-97.09),DEN=(39.74,-105.02),DET=(42.34,-83.05),GB=(44.5,-88.06),HOU=(29.68,-95.41),IND=(39.76,-86.16),JAX=(30.32,-81.64),KC=(39.05,-94.48),LA=(33.95,-118.34),LAC=(33.95,-118.34),LV=(36.09,-115.18),MIA=(25.96,-80.24),MIN=(44.97,-93.26),NE=(42.09,-71.26),NO=(29.95,-90.08),NYG=(40.81,-74.07),NYJ=(40.81,-74.07),PHI=(39.9,-75.17),PIT=(40.45,-80.02),SEA=(47.6,-122.33),SF=(37.4,-121.97),TB=(27.98,-82.5),TEN=(36.17,-86.77),WAS=(38.91,-76.86),OAK=(37.75,-122.2),SD=(32.78,-117.12),STL=(38.63,-90.19))
def miles(a,b):
    a,b=np.radians(a),np.radians(b);h=np.sin((b[0]-a[0])/2)**2+np.cos(a[0])*np.cos(b[0])*np.sin((b[1]-a[1])/2)**2
    return float(3959*2*np.arcsin(np.sqrt(h)))
def feats(G,C,sport):
    """G: sorted rows date,season,home,away,hs,as_,neutral. Adds pre-game features + display info."""
    K,HF=(20,2.2) if sport=='nfl' else (14,2.4)
    elo=defaultdict(float);off=defaultdict(float);de=defaultdict(float);hist=defaultdict(lambda:deque(maxlen=60));h2h=defaultdict(list);loc={};lg=22.5 if sport=='nfl' else 114.;seas={}
    a=.12 if sport=='nfl' else .07;R=[];info={}
    for g in G.itertuples():
        f={};inf={}
        for s,t in(('h',g.home),('a',g.away)):
            if seas.get(t)!=g.season:
                f0=.62 if sport=='nfl' else .7;elo[t]*=f0;off[t]*=f0;de[t]*=f0;seas[t]=g.season
            H=[x for x in hist[t]];L10=H[-10:];cs=[x for x in H if x['season']==g.season]
            rest=min((g.date-H[-1]['date']).total_seconds()/86400,14) if H else 7
            here=C[g.home];last=H[-1]['at'] if H and rest<(14 if sport=='nfl' else 6) else C[t]
            if sport=='nfl': last=C[t]
            wk=[x for x in H if (g.date-x['date']).days<(28 if sport=='nfl' else 7)]
            trip=0
            for x in reversed(H):
                if x['home']: break
                trip+=1
            trip=0 if t==g.home else trip+1
            mt=miles(last,here);m30=sum(x['miles'] for x in H if (g.date-x['date']).days<(28 if sport=='nfl' else 10))
            venue=[x for x in cs if x['home']==(t==g.home)]
            f.update({s+'m10':np.mean([x['m'] for x in L10]) if L10 else 0,s+'w10':np.mean([x['m']>0 for x in L10]) if L10 else .5,s+'m3':np.mean([x['m'] for x in L10[-3:]]) if L10 else 0,
              s+'ven':sum(x['m'] for x in venue[-10:])/(len(venue[-10:])+4),s+'rest':min(rest,10 if sport=='nfl' else 5),s+'b2b':float(rest<1.6),s+'g7':len(wk),s+'mi':mt/1000,s+'m30':m30/1000,s+'trip':min(trip,6)})
            inf[s]=dict(l10=[(x['date'].strftime('%b %-d'),x['opp'],int(x['home']),int(x['pf']),int(x['pa'])) for x in L10],rest=round(rest,1),miles=round(mt),mwin=round(m30+mt),trip=trip,b2b=bool(rest<1.6),
              rec=[sum(x['m']>0 for x in cs),sum(x['m']<0 for x in cs)],split=[sum(x['m']>0 for x in venue),sum(x['m']<0 for x in venue)],road=sum(1 for x in L10 if not x['home']),g7=len(wk))
        k=tuple(sorted((g.home,g.away)));mt=h2h[k][-5:]
        hm=[(z['hs']-z['as_'])*(1 if z['home']==g.home else -1) for z in mt];w=np.array([.6**(len(hm)-1-i) for i in range(len(hm))])
        f['h2h']=float((np.array(hm)*w).sum()/(w.sum()+2)) if hm else 0;f['h2hlast']=hm[-1] if hm else 0
        inf['h2h']=[dict(d=z['date'].strftime('%b %-d, %Y'),home=z['home'],away=z['away'],hs=int(z['hs']),as_=int(z['as_'])) for z in mt[::-1]]
        f['elo']=elo[g.home]-elo[g.away];hf=0 if g.neutral else 1;f['hf']=hf
        f['eh']=off[g.home]+de[g.away];f['ea']=off[g.away]+de[g.home];f['pace']=f['eh']+f['ea'];f['lg']=lg
        R.append(f);info[g.gid]=inf
        if g.hs==g.hs:
            m=g.hs-g.as_;ex=f['elo']+HF*hf
            u=(K/100.)*(np.clip(m,-28,28)-ex)*(.55 if sport=='nba' else .6);elo[g.home]+=u;elo[g.away]-=u
            eh=lg+f['eh']+HF*hf/2;ea=lg+f['ea']-HF*hf/2
            off[g.home]+=a*(g.hs-eh)*.6;de[g.away]+=a*(g.hs-eh)*.6;off[g.away]+=a*(g.as_-ea)*.6;de[g.home]+=a*(g.as_-ea)*.6
            lg+=.004*((g.hs+g.as_)/2-lg)
            for t,o,pf,pa,h in((g.home,g.away,g.hs,g.as_,1),(g.away,g.home,g.as_,g.hs,0)):
                last=hist[t][-1]['at'] if hist[t] and sport=='nba' and (g.date-hist[t][-1]['date']).days<6 else C[t]
                hist[t].append(dict(date=g.date,season=g.season,opp=o,home=h==1,pf=pf,pa=pa,m=pf-pa,at=C[g.home],miles=miles(last,C[g.home])))
            h2h[k].append(dict(date=g.date,home=g.home,away=g.away,hs=g.hs,as_=g.as_))
    return pd.concat([G.reset_index(drop=True),pd.DataFrame(R)],axis=1),info
def missing(sport):
    """share of recent production (minutes-weighted) absent per team-game"""
    d=nba_logs();d['v']=(d.pts+1.2*d.reb+1.5*d.ast+2*(d.stl+d.blk)-d.tov)
    d=d.sort_values('date');out={};st={};U=L('nba_up');G=L('nba_games')
    seq=[(k,x) for k,x in d.groupby('gid',sort=False)];names={}
    def miss(team,when,played):
        z=[(p,s) for p,s in st.items() if s[0]==team and (when-s[2]).days<35];return z,[(p,s) for p,s in z if p not in played]
    for gid,x in seq:
        when=x.date.iloc[0]
        for t,y in x.groupby('team'):
            _,ms=miss(t,when,set(y.pid));out[(gid,t)]=sum(max(s[1]-9,0) for _,s in ms)
        for r in x.itertuples():
            o=st.get(r.pid);st[r.pid]=(r.team,r.v if o is None else .85*o[1]+.15*r.v,r.date);names[r.pid]=r.name
    for gid,u in U.items():
        g=G[gid];when=pd.Timestamp(g['date']);O={a[0] for a in u['inj'] if a[3] in('Out','Doubtful')}
        for t in(g['home'],g['away']): out[(gid,t)]=sum(max(s[1]-9,0) for p,s in st.items() if s[0]==t and (when-s[2]).days<35 and p in O) 
    return out,st
def nba_frame():
    G=L('nba_games');B=L('nba_box');U=L('nba_up')
    g=pd.DataFrame([x for x in G.values() if x['stype'] in(2,3,5) and x['status'] in('STATUS_FINAL','STATUS_SCHEDULED') and x['home'] in NBAC and x['away'] in NBAC]).rename(columns={'id':'gid'})
    g.loc[g.status!='STATUS_FINAL',['hs','as_']]=np.nan;g['date']=pd.to_datetime(g.date)
    pc={**{i:(u['spread'],u['total']) for i,u in U.items()},**{i:(b['spread'],b['total']) for i,b in B.items()}}
    g['spread']=[pc.get(i,(None,None))[0] if pc.get(i,(None,))[0] is not None else s for i,s in zip(g.gid,g.spread)];g['total']=[pc.get(i,(None,None))[1] if pc.get(i,(None,None))[1] is not None else s for i,s in zip(g.gid,g.total)]
    g['mk']=-pd.to_numeric(g.spread);g['mt']=pd.to_numeric(g.total)
    g,info=feats(g.sort_values('date').reset_index(drop=True),NBAC,'nba');ms,st=missing('nba')
    g['hmiss']=[ms.get((i,t),0) for i,t in zip(g.gid,g.home)];g['amiss']=[ms.get((i,t),0) for i,t in zip(g.gid,g.away)];g['wk']=0
    return g,info
WX_COLS=['wind','cold','outd']
def nfl_frame(wx={}):
    g=pd.read_csv('data/games.csv',low_memory=False);g=g[g.season>=2012]
    g=g.rename(columns=dict(home_team='home',away_team='away',home_score='hs',away_score='as_',spread_line='mk',total_line='mt'))
    g['gid']=[str(int(e)) if e==e else i for e,i in zip(g.espn,g.game_id)];g['date']=pd.to_datetime(g.gameday+' '+g.gametime.fillna('13:00')).dt.tz_localize('America/New_York').dt.tz_convert('UTC')
    g['neutral']=g.location=='Neutral';g=g.sort_values('date').reset_index(drop=True)
    g['outd']=(g.roof.isin(['outdoors','open'])).astype(float)
    for i,w in wx.items():
        k=g.index[g.gid==i]
        if len(k): g.loc[k,'temp']=w['temp'];g.loc[k,'wind']=w['wind']
    g['temp0'],g['wind0']=g.temp,g.wind
    g['wind']=np.where(g.outd==1,g.wind.fillna(8),0);g['cold']=np.where(g.outd==1,np.clip(45-g.temp.fillna(60),0,45),0)
    q={};hq=[];aq=[]
    for r in g.itertuples():
        for t,b,o in((r.home,r.home_qb_id,hq),(r.away,r.away_qb_id,aq)):
            z=q.setdefault(t,deque(maxlen=8));o.append(float(1-np.mean([x==b for x in z])) if z and b==b else 0.)
        if r.hs==r.hs: q[r.home].append(r.home_qb_id);q[r.away].append(r.away_qb_id)
    g['hmiss']=hq;g['amiss']=aq
    g,info=feats(g,NFLC,'nfl');return g,info
BASE=['elo','hf','eh','ea','pace','hm10','am10','hw10','aw10','hm3','am3','hven','aven','hrest','arest','hb2b','ab2b','hg7','ag7','hmi','ami','hm30','am30','atrip','h2h','h2hlast','hmiss','amiss']
def walk(g,sport,start):
    X0=BASE+(WX_COLS if sport=='nfl' else []);g=g.copy();g['margin']=g.hs-g.as_;g['tot']=g.hs+g.as_
    g['bk']=g.date.dt.tz_convert('America/New_York').dt.date.map(lambda d:(pd.Timestamp(d)-pd.Timedelta(days=(pd.Timestamp(d).weekday()-1)%7)).date())
    for c in('m0','t0','m1','t1'): g[c]=np.nan
    al=300 if sport=='nfl' else 200
    for b in sorted(g.bk[g.date>=start].unique()):
        tr=g[(g.bk<b)&g.margin.notna()];tr=tr.iloc[250:];te=g.index[(g.bk==b)]
        w=.5**((pd.Timestamp(b)-pd.to_datetime(tr.bk)).dt.days/(1100 if sport=='nfl' else 500))
        for y,c in(('margin','m0'),('tot','t0')):
            f=X0+['lg'];p=make_pipeline(StandardScaler(),Ridge(al)).fit(tr[f],tr[y]-(2*tr.lg if y=='tot' else 0),ridge__sample_weight=w);g.loc[te,c]=p.predict(g.loc[te,f])+(2*g.loc[te,'lg'] if y=='tot' else 0)
        # market-aware: learn a (heavily regularised) correction to the line
        t2=tr[tr.mk.notna()&tr.mt.notna()];w2=w[t2.index];k=te[g.loc[te,'mk'].notna()&g.loc[te,'mt'].notna()]
        if len(k):
            for y,c,l in(('margin','m1','mk'),('tot','t1','mt')):
                if len(t2)<150: g.loc[k,c]=.8*g.loc[k,l]+.2*g.loc[k,'m0' if y=='margin' else 't0'];continue
                f=X0;p=make_pipeline(StandardScaler(),Ridge(4000 if sport=='nfl' else 3000)).fit(t2[f],t2[y]-t2[l],ridge__sample_weight=w2);g.loc[k,c]=g.loc[k,l]+p.predict(g.loc[k,f])
    return g
def report(g,name):
    x=g[g.margin.notna()&g.m1.notna()&(g.margin!=0)]
    r=lambda c:f"MAE {abs(x.margin-x[c]).mean():.2f} win {((x[c]>0)==(x.margin>0)).mean():.3f}"
    a=x[(x.margin!=x.mk)]
    print(name,len(x),'| stats',r('m0'),'| line',r('mk'),'| blend',r('m1'),'| tot',*(round(abs(x.tot-x[c]).mean(),2) for c in('t0','mt','t1')))
    for c in('m0','m1'):
        e=a[c]-a.mk;ok=(e>0)==(a.margin>a.mk);q=abs(e)>=abs(e).quantile(.75);print('   ATS',c,round(ok.mean(),3),'top quartile',round(ok[q].mean(),3),q.sum())
if __name__=='__main__':
    n,_=nfl_frame();n=walk(n,'nfl',pd.Timestamp('2021-08-01',tz='UTC'))
    for s in range(2021,2027): report(n[n.season==s],f'NFL {s}')
    report(n,'NFL all')
    b,_=nba_frame();b=walk(b,'nba',pd.Timestamp('2025-10-01',tz='UTC'))
    for s in(2026,2027): report(b[b.season==s],f'NBA {s}')
