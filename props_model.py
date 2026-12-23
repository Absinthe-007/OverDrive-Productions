"""Player projections + over/under picks. Walk-forward by week; only lines known to be pre-game are graded."""
import warnings;warnings.filterwarnings('ignore')
from games_model import *
from sklearn.ensemble import HistGradientBoostingRegressor
SB=dict(nba=['pts','reb','ast','fg3','stl','blk'],nfl=['pass_yds','cmp','pass_att','pass_td','ints','rush_yds','carries','rec_yds','rec','tackles'])
COMBO=dict(nba=dict(pra=['pts','reb','ast'],pr=['pts','reb'],pa=['pts','ast'],ra=['reb','ast']),nfl=dict(rush_rec=['rush_yds','rec_yds']))
USE=dict(nba={s:'min' for s in SB['nba']},nfl=dict(pass_yds='pass_att',cmp='pass_att',pass_att='pass_att',pass_td='pass_att',ints='pass_att',rush_yds='carries',carries='carries',rec_yds='targets',rec='targets',tackles='tackles'))
def pg(sport,p):
    p=str(p)
    if sport=='nba': return {'G':'G','PG':'G','SG':'G','F':'F','SF':'F','PF':'F','C':'C'}.get(p,'F')
    return {'QB':'QB','RB':'RB','FB':'RB','HB':'RB','WR':'WR','TE':'TE'}.get(p,'LB' if 'LB' in p else 'DB' if p in('CB','S','SS','FS','DB','SAF') else 'DL' if p in('DE','DT','NT','DL','EDGE') else 'OT')
def add_upcoming(d,g,sport,out):
    """one blank row per likely-active player in each scheduled game"""
    up=g[g.hs.isna()&(g.date>=pd.Timestamp.now(tz='UTC')-pd.Timedelta(hours=6))].sort_values('date');lim=pd.Timestamp.now(tz='UTC')+pd.Timedelta(days=8 if sport=='nfl' else 4);up=up[up.date<lim]
    lines_up=lines(sport);lp=lines_up[~lines_up.final].groupby('gid').pid.agg(set).to_dict()
    last=d.dropna(subset=['pid']).groupby('pid').tail(1);R=[]
    maxd=d.date.max()
    for x in up.itertuples():
        for t,o,h in((x.home,x.away,1),(x.away,x.home,0)):
            z=last[(last.team==t)&(last.date>=maxd-pd.Timedelta(days=29 if sport=='nfl' else 16))]
            for r in z.itertuples():
                if r.pid in out and r.pid not in lp.get(x.gid,()): continue
                R.append(dict(gid=x.gid,date=x.date if sport=='nba' else x.date.tz_convert('America/New_York').normalize().tz_localize(None),pid=r.pid,name=r.name,pos=getattr(r,'pos'),team=t,opp=o,ishome=h,season=x.season,up=1,start=getattr(r,'start',0)))
    d=d.copy();d['up']=0
    return pd.concat([d,pd.DataFrame(R)],ignore_index=True)
def feat_players(d,sport,g):
    d=d.sort_values(['date','gid']).reset_index(drop=True);d['pg']=[pg(sport,p) for p in d.pos];d['ishome']=d.ishome.astype(float)
    # game context (team perspective)
    k=g.set_index('gid');k=k[~k.index.duplicated()]
    j=d.gid.map
    sg=np.where(d.ishome==1,1,-1)
    mk=k.mk.fillna(k.m0) if 'm0' in k else k.mk;mt=k.mt.fillna(k.t0) if 't0' in k else k.mt
    d['spr']=(j(mk)*sg).astype(float);d['tot']=j(mt).astype(float);d['imp']=(d.tot+d.spr)/2
    for c in('rest','trip','mi'): d[c]=np.where(d.ishome==1,j(k['h'+c]),j(k['a'+c]))
    d['missT']=np.where(d.ishome==1,j(k.hmiss),j(k.amiss));d['missO']=np.where(d.ishome==1,j(k.amiss),j(k.hmiss))
    if sport=='nfl': d['wind']=j(k.wind).astype(float);d['cold']=j(k.cold).astype(float);d['outd']=j(k.outd).astype(float)
    use=sorted(set(USE[sport].values()));cols=list(dict.fromkeys(SB[sport]+use))
    gp=d.groupby('pid',sort=False)
    for c in cols:
        s=gp[c].shift().groupby(d.pid,sort=False);z=lambda r:r.reset_index(level=0,drop=True)
        d['e4_'+c]=z(s.ewm(halflife=2.5,ignore_na=True).mean());d['e15_'+c]=z(s.ewm(halflife=9 if sport=='nba' else 6,ignore_na=True).mean());d['l10_'+c]=z(s.rolling(10,min_periods=1).mean())
    d['n']=gp.cumcount()
    if sport=='nba': d['st5']=gp['start'].transform(lambda x:x.shift().rolling(5,min_periods=1).mean())
    for c in SB[sport]:
        # opponent: what this defence allows to the position vs league norm, last ~12 games, shrunk
        t=d.groupby(['gid','date','opp','pg'],as_index=False,sort=False)[c].sum(min_count=1).sort_values('date')
        t['lg']=t.groupby('pg')[c].transform(lambda x:x.shift().rolling(600 if sport=='nba' else 250,min_periods=20).mean())
        t['al']=t.groupby(['opp','pg'])[c].transform(lambda x:x.shift().rolling(12 if sport=='nba' else 8,min_periods=1).mean());m=t.groupby(['opp','pg']).cumcount().clip(upper=12)
        t['of_'+c]=(1+(t.al/t.lg-1)*(m/(m+8))).clip(.5,1.7).fillna(1)
        d=d.merge(t[['gid','opp','pg','of_'+c]],on=['gid','opp','pg'],how='left')
        # player vs this opponent and home/road, shrunk deviations from his own norm
        dv=(d[c]-d['e15_'+c]);q=dv.groupby([d.pid,d.opp]);cs=q.shift().fillna(0).groupby([d.pid,d.opp]).cumsum();n=q.cumcount();d['vs_'+c]=cs/(n+4)
        q=dv.groupby([d.pid,d.ishome]);cs=q.shift().fillna(0).groupby([d.pid,d.ishome]).cumsum();n=q.cumcount();d['ha_'+c]=cs/(n+15)
    d=d.copy();d['bk']=(d.date.dt.tz_convert('America/New_York').dt.tz_localize(None) if d.date.dt.tz is not None else d.date).dt.normalize();d['bk']=d.bk-pd.to_timedelta((d.bk.dt.weekday-1)%7,unit='D')
    return d
def X(d,c,sport):
    u=USE[sport][c];f=pd.DataFrame({'e4':d['e4_'+c],'e15':d['e15_'+c],'l10':d['l10_'+c],'u4':d['e4_'+u],'u15':d['e15_'+u]})
    f['rt']=(d['e15_'+c]/(d['e15_'+u]+.5))*(.5*d['e4_'+u]+.5*d['e15_'+u]);f['opp']=f.e15*(d['of_'+c]-1);f['of']=d['of_'+c];f['vs']=d['vs_'+c];f['ha']=d['ha_'+c]
    for z in ['ishome','spr','tot','imp','rest','trip','mi','missT','missO','n']+(['st5'] if sport=='nba' else ['wind','cold','outd']): f[z]=d[z]
    f['sc']=f.e15*(d.imp/(d.imp.median())-1);f['ms']=f.e15*d.missT;f['ab']=f.e15*abs(d.spr);f['b2']=f.e15*(d.rest<1.6);f['wd']=f.e15*d['wind'] if sport=='nfl' else 0
    return f.astype(float)
ELIG=dict(pass_yds=['QB'],cmp=['QB'],pass_att=['QB'],pass_td=['QB'],ints=['QB'],rush_yds=['QB','RB','WR'],carries=['QB','RB','WR'],rec_yds=['RB','WR','TE'],rec=['RB','WR','TE'],tackles=['LB','DB','DL'])
def project(d,sport,start):
    import os
    cf=f'data/proj_{sport}.pkl';pc=['p_'+c for c in SB[sport]];cut=d.bk[d.up==1].min() if (d.up==1).any() else d.bk.max()
    cut=min(cut,pd.Timestamp.now().normalize()-pd.Timedelta(days=8));old=None
    if os.path.exists(cf):
        old=pd.read_pickle(cf);old=old[old.bk<cut];key=old.set_index(['gid','pid']);ix=pd.MultiIndex.from_frame(d[['gid','pid']])
        for c in pc: d['old_'+c]=key[c].reindex(ix).values
        have=set(old.bk.unique())
    else: have=set()
    bks=sorted(b for b in d.bk.unique() if b>=start and b not in have)
    for c in SB[sport]:
        d['p_'+c]=np.nan;u=USE[sport][c];ok=d['e15_'+c].notna()&(d['e15_'+u]>(8 if sport=='nba' else {'pass_att':8,'carries':1.5,'targets':1.2,'tackles':1.5}[u]))
        if sport=='nfl': ok&=d.pg.isin(ELIG[c])
        D=d[ok];F=X(D,c,sport);F=F.fillna(F.median()).fillna(0)
        for b in bks:
            tr=(D.bk<b)&D[c].notna()&(D.n>=3);te=D.bk==b
            if not te.any() or tr.sum()<200: continue
            w=.5**((b-D.bk[tr]).dt.days/300)
            r=make_pipeline(StandardScaler(),Ridge(60)).fit(F[tr],D[c][tr],ridge__sample_weight=w)
            h=HistGradientBoostingRegressor(max_iter=70,learning_rate=.05,max_leaf_nodes=10,min_samples_leaf=60,l2_regularization=10,loss='squared_error').fit(F[tr],D[c][tr],sample_weight=w)
            d.loc[D.index[te],'p_'+c]=np.clip(.6*r.predict(F[te])+.4*h.predict(F[te]),0,None)
        if old is not None: d['p_'+c]=d['p_'+c].fillna(d['old_p_'+c])
    d[(d.up==0)&(d.bk>=start)][['gid','pid','bk']+pc].dropna(subset=pc,how='all').drop_duplicates(['gid','pid']).to_pickle(cf)
    for c,z in COMBO[sport].items(): d['p_'+c]=sum(d['p_'+x].fillna(0) for x in z).where(d[['p_'+x for x in z]].notna().any(axis=1));d['e15_'+c]=sum(d['e15_'+x] for x in z)
    return d
def dv(a):
    try: a=float(a)
    except: return np.nan
    return 100/(a+100) if a>0 else -a/(100-a)
def picks(d,sport,start):
    l=lines(sport);l=l[(~l.late)|(l.cur==l.open)|(~l.final)].copy()
    st=SB[sport]+list(COMBO[sport]);m=pd.concat([d[['gid','pid','name','pg','team','opp','ishome','bk','up','n','season']].assign(stat=s,proj=d['p_'+s],act=d[s],e15=d['e15_'+s]) for s in st])
    m=m.dropna(subset=['pid','gid']).drop_duplicates(['gid','pid','stat']);x=l.merge(m,on=['gid','pid','stat']).dropna(subset=['proj']);x=x[~x.final|x.act.notna()]
    a,b=x.po.map(dv),x.pu.map(dv);s=a+b;x['imp']=np.where((s>1.0)&(s<1.2),a/s,.5)
    x['sd']=1.+.0*x.cur
    base={'pts':1.35,'reb':1.1,'ast':1.05,'fg3':.95,'stl':1,'blk':1,'pra':1.35,'pr':1.35,'pa':1.35,'ra':1.1,'pass_yds':4.3,'cmp':1.25,'pass_att':1.25,'pass_td':.85,'ints':.9,'rush_yds':3.6,'carries':1.3,'rec_yds':3.9,'rec':1.1,'tackles':1.1,'rush_rec':3.9}
    x['sd']=x.stat.map(base)*np.sqrt(x.cur.clip(lower=.5)+.5);x['z']=(x.proj-x.cur)/x.sd;x['ze']=(x.e15-x.cur)/x.sd
    x['li']=np.log(x.imp/(1-x.imp));x=x.sort_values('date').reset_index(drop=True);x['p']=np.nan;x['fp']=np.nan;x['over']=(x.act>x.cur).astype(float);x['push']=x.act==x.cur
    # hook: whole vs half lines, small-count skew
    x['low']=1/(x.cur+.5)
    sd=pd.get_dummies(x.stat,dtype=float);x['z']=np.tanh(x.z*1.5)/1.5;x['ze']=np.tanh(x.ze*1.5)/1.5;F=pd.concat([x[['z','ze','li','low']].clip(-3,3).fillna(0),sd*.5],axis=1)
    for b in sorted(x.bk.unique()):
        te=x.bk==b;tr=(x.bk<b)&~x.push&x.final
        if tr.sum()<1500: q=1/(1+np.exp(-(.45*F.z[te]+F.li[te]-.08)))
        else:
            q=LogisticRegression(C=.02,max_iter=500).fit(F[tr],x.over[tr]).predict_proba(F[te])[:,1]
        x.loc[te,'p']=q
        # how far to move off the book's number, learned per stat from earlier weeks only
        W=np.arange(0,.81,.05);old=x[(x.bk<b)&x.final]
        for t_,i in x[te].groupby('stat').groups.items():
            o=old[old.stat==t_];n=len(o);w=0
            if n>150: w=W[np.argmin([abs(o.act-(o.cur+k*(o.proj-o.cur))).mean() for k in W])]*n/(n+400)
            x.loc[i,'fp']=x.cur[i]+w*(x.proj-x.cur)[i]
    if sport=='nfl': x['p']=x.p.clip(.42,.58) # higher ratings have not proven out in testing
    x['side']=np.where(x.p>=.5,'O','U');x['conf']=np.maximum(x.p,1-x.p);x['hit']=np.where(x.push,np.nan,(x.side=='O')==(x.over==1))
    return x
def run(sport,g,out,start,pstart):
    d=nba_logs() if sport=='nba' else nfl_logs()
    if sport=='nfl':
        d['pos']=d.position;d['headshot']=d.headshot_url
        d=d[['gid','date','season','pid','name','pos','team','opp','ishome','headshot','targets',*SB['nfl'],'rush_rec']][[pg('nfl',p)!='OT' for p in d.pos]]
    d=d[d.pid.notna()].copy()
    d=add_upcoming(d,g,sport,out);d=feat_players(d,sport,g);d=project(d,sport,start);return d,picks(d,sport,pstart)
def score(x,name):
    y=x[x.final&x.hit.notna()];print(name,len(y),'hit',y.hit.mean().round(4),'over base',y.over.mean().round(3))
    y=y.assign(cb=pd.cut(y.conf,[.5,.52,.55,.58,.62,.7,1]));print(y.groupby('cb').agg(n=('hit','size'),hit=('hit','mean'),conf=('conf','mean')).round(3))
    for s in('proj','fp','cur'): y['a_'+s]=abs(y.act-y[s])
    print(y.groupby('stat').agg(n=('hit','size'),hit=('hit','mean'),proj=('a_proj','mean'),blend=('a_fp','mean'),line=('a_cur','mean'),fav=('imp',lambda i:0)).round(3).to_string());print(y.groupby('pg').hit.agg(['size','mean']).round(3).T.to_string());print(y.groupby('bk').hit.agg(['size','mean']).round(3).T.to_string())
if __name__=='__main__':
    import time;t=time.time()
    n,_=nfl_frame();n=walk(n,'nfl',pd.Timestamp('2026-08-01',tz='UTC'));d,x=run('nfl',n,set(),pd.Timestamp('2026-08-25'),None);x=x[x.season==2026];score(x,'NFL');print(time.time()-t,(d.up==1).sum(),flush=True);d.to_pickle('/tmp/d_%d.pkl'%len(d));x.to_pickle('/tmp/x_%d.pkl'%len(x))
    n,_=nba_frame();n=walk(n,'nba',pd.Timestamp('2026-03-01',tz='UTC'));d,x=run('nba',n,set(),pd.Timestamp('2026-04-01'),None)
    y=x[x.imp!=.5];y=y[y.final&~y.push];print('fav by price hit',((y.imp>.5)==(y.over==1)).mean());score(x[x.season==2027],'NBA');print(time.time()-t,(d.up==1).sum(),flush=True);d.to_pickle('/tmp/d_%d.pkl'%len(d));x.to_pickle('/tmp/x_%d.pkl'%len(x))
