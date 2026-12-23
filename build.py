"""Run everything -> site/data.json + site/graded.json"""
from props_model import *
import re,os,math,datetime as dt,fetch
NOW=pd.Timestamp.now(tz='UTC');os.makedirs('site',exist_ok=True)
SD=dict(nfl=12.6,nba=13.8)
cdf=lambda z:.5*(1+math.erf(z/math.sqrt(2)))
def weather(g):
    W={};up=g[g.hs.isna()&(g.date>NOW-pd.Timedelta(hours=4))&(g.date<NOW+pd.Timedelta(days=9))&(g.outd==1)]
    for r in up.itertuples():
        a,b=NFLC[r.home];d=r.date.strftime('%Y-%m-%d');e=(r.date+pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        j=fetch.get(f'https://api.open-meteo.com/v1/forecast?latitude={a}&longitude={b}&hourly=temperature_2m,precipitation_probability,precipitation,snowfall,wind_speed_10m,wind_gusts_10m&temperature_unit=fahrenheit&wind_speed_unit=mph&start_date={d}&end_date={e}&timezone=UTC')
        if not j: continue
        h=j['hourly'];k=h['time'].index(r.date.strftime('%Y-%m-%dT%H:00'));s=slice(k,k+4);m=lambda c,f:f([x for x in h[c][s] if x is not None] or [0])
        W[r.gid]=dict(temp=round(m('temperature_2m',np.mean)),wind=round(m('wind_speed_10m',np.mean)),gust=round(m('wind_gusts_10m',max)),rain=round(m('precipitation_probability',max)),snow=round(m('snowfall',sum),1))
    return W
def nfl_out():
    O=set();N={};ab={'LAR':'LA','WSH':'WAS'}
    for t in L('nfl_inj').get('injuries',[]):
        for z in t['injuries']:
            m=re.search(r'/id/(\d+)',json.dumps(z['athlete'].get('links',[])))
            if m and z['status'] in('Out','Doubtful','Injured Reserve'):
                O.add(m[1]);k=z['athlete'].get('team',{}).get('abbreviation');k=ab.get(k,k);N.setdefault(k,[]).append([m[1],z['athlete']['displayName'],'IR' if z['status']=='Injured Reserve' else z['status']])
    return O,N
def out(sport,g,info,d,x,outs,wx):
    lim=NOW+pd.Timedelta(days=8 if sport=='nfl' else 4);up=g[g.hs.isna()&(g.date>NOW-pd.Timedelta(hours=4))&(g.date<lim)].sort_values('date');G=[]
    us=d[(d.up==1)];use='e15_min' if sport=='nba' else None
    for r in up.itertuples():
        m=r.m1 if r.m1==r.m1 else r.m0;t=r.t1 if r.t1==r.t1 else r.t0;f=info[r.gid];n=lambda v,k=1:None if v!=v else round(float(v),k)
        G.append(dict(id=r.gid,sp=sport,dt=r.date.isoformat(),h=r.home,a=r.away,ph=n((t+m)/2),pa=n((t-m)/2),m=n(m),t=n(t),win=n(cdf(m/SD[sport]),3),mk=n(r.mk),mt=n(r.mt),sm=n(r.m0),st=n(r.t0),neutral=bool(r.neutral),
          hi=f['h'],ai=f['a'],h2h=f['h2h'],wx=wx.get(r.gid),roof=bool(sport=='nfl' and r.outd==0),out={k:outs(r.gid,k) for k in(r.home,r.away)},wk=int(r.week) if sport=='nfl' else None))
    ids={q['id'] for q in G};st=SB[sport]+list(COMBO[sport]);P=[]
    ln={(r.gid,r.pid,r.stat):r for r in x[~x.final].itertuples()};qb={}
    if sport=='nfl': qb={(r.gid,t):q for r in up.itertuples() for t,q in((r.home,r.home_qb_name),(r.away,r.away_qb_name))}
    hist={p:z for p,z in d[(d.up==0)&d.pid.isin(us.pid)].groupby('pid')}
    for r in us.drop_duplicates(['gid','pid']).to_dict('records'):
        if r['gid'] not in ids: continue
        L1=[];has=any((r['gid'],r['pid'],s) in ln for s in st)
        if sport=='nfl' and r['pg']=='QB' and not has and qb.get((r['gid'],r['team']))!=r['name']: continue
        z=hist.get(r['pid'])
        if z is None: continue
        z10=z.tail(10);vs=z[z.opp==r['opp']].tail(5)
        for s in st:
            pj=r.get('p_'+s);l=ln.get((r['gid'],r['pid'],s))
            if l is None and (pj!=pj or pj is None or s in COMBO[sport] or (sport=='nba' and s in('stl','blk') and pj<.6)): continue
            e=dict(s=s,p=round(float(l.fp if l is not None else pj),1))
            if l is not None:
                pr=l.po if l.side=='O' else l.pu;pr=int(float(pr)) if pr not in(None,'') and pr==pr else None
                e.update(l=l.cur,k=l.side,c=round(float(l.conf),3),o=pr)
                if pr: e['ev']=round(float(l.conf*(1+(pr/100 if pr>0 else 100/-pr))-1),3)
            q=z10[s].dropna();e['r']=[round(float(v)) for v in q]
            if len(vs): e['v']=[[a.strftime('%b %-d %y'),round(float(v))] for a,v in zip(vs.date,vs[s]) if v==v]
            of=r.get('of_'+s)
            if of is not None and of==of: e['f']=round(float(of),2)
            L1.append(e)
        if L1: P.append(dict(g=r['gid'],id=r['pid'],n=r['name'],pos=r['pg'],t=r['team'],op=r['opp'],h=int(r['ishome']),d=[a.strftime('%b %-d') for a in z10.date],o=list(z10.opp),x=L1))
    return G,P
TIER=lambda c:0 if c<.53 else 1 if c<.56 else 2
def grade(sport,g,x,wk0):
    y=x[x.final&x.hit.notna()&(x.season==(2026 if sport=='nfl' else 2027))].copy();y['w']=y.bk.dt.strftime('%Y-%m-%d')
    pr=pd.to_numeric(pd.Series(np.where(y.side=='O',y.po,y.pu),index=y.index),errors='coerce');pay=np.where(pr>0,pr/100,100/abs(pr));y['r']=np.where(y.hit==1,pay,-1.);y.loc[pr.isna(),'r']=np.nan;y['ev']=y.conf*(1+pay)-1
    y['tier']=y.conf.map(TIER);y['val']=(y.ev>.03).astype(int);y['ae']=abs(y.act-y.fp);y['ael']=abs(y.act-y.cur)
    c=y.groupby(['w','stat','pg','tier','val']).agg(n=('hit','size'),h=('hit','sum'),r=('r',lambda s:s.sum(min_count=1)),nr=('r','count'),ae=('ae','sum'),al=('ael','sum'),ac=('act','sum')).reset_index()
    C=[[a.w,a.stat,a.pg,a.tier,a.val,int(a.n),int(a.h),None if a.r!=a.r else round(a.r,2),int(a.nr),round(a.ae,1),round(a.al,1),round(a.ac,1)] for a in c.itertuples()]
    wks=sorted(y.w.unique())[-2:];z=y[y.w.isin(wks)].sort_values('conf',ascending=False)
    z['date']=pd.to_datetime(z.date).dt.tz_convert('America/New_York').dt.strftime('%Y-%m-%d');Z=[[sport,a.w,a.date,a.name_,a.pg,a.team,a.opp,a.stat,a.cur,round(a.fp,1),a.side,round(a.conf,3),int(a.act),int(a.hit)] for a in z.rename(columns={'name':'name_'}).itertuples()]
    e=g[g.margin.notna()&g.m1.notna()&(g.date>=wk0)].copy();e=e[e.margin!=0];e['w']=[str(b) for b in e.bk]
    e['win']=(e.m1>0)==(e.margin>0);e['fav']=np.where(e.mk==0,.5,((e.mk>0)==(e.margin>0)).astype(float));e['ats']=np.where(e.margin==e.mk,np.nan,((e.m1>e.mk)==(e.margin>e.mk)).astype(float));e['ou']=np.where(e.tot==e.mt,np.nan,((e.t1>e.mt)==(e.tot>e.mt)).astype(float))
    e['em']=abs(e.margin-e.m1);e['emk']=abs(e.margin-e.mk);e['et']=abs(e.tot-e.t1)
    E=[[w,len(q),int(q.win.sum()),float(q.fav.sum()),int(q.ats.count()),int(q.ats.sum()),int(q.ou.count()),int(q.ou.sum()),round(q.em.sum(),1),round(q.emk.sum(),1),round(q.et.sum(),1)] for w,q in e.groupby('w')]
    F=[[w,r.date.strftime('%Y-%m-%d'),r.away,r.home,int(r.as_),int(r.hs),round((r.t1-r.m1)/2,1),round((r.t1+r.m1)/2,1),round(cdf(r.m1/SD[sport]),2),int(r.win)] for w,q in e.groupby('w') for r in q.itertuples() if w in sorted(e.w.unique())[-2:]]
    return dict(props=C,games=E),Z,F
def ledger(sport,x):
    """lock each pick the last time it is seen before the game starts; grade the locked version afterwards"""
    f='data/ledger.json';D=json.load(open(f)) if os.path.exists(f) else {};act={(r.gid,r.pid,r.stat):r.act for r in x[x.final].itertuples()}
    for r in x[~x.final].itertuples():
        if pd.Timestamp(r.date)>NOW: D[f'{sport}|{r.gid}|{r.pid}|{r.stat}']=[r.side,float(r.cur),round(float(r.conf),3),NOW.isoformat()[:16]]
    json.dump(D,open(f,'w'),separators=(',',':'));n=h=0
    for k,v in D.items():
        s,g,p,t=k.split('|');a=act.get((g,p,t))
        if s==sport and a is not None and a!=v[1]: n+=1;h+=(a>v[1])==(v[0]=='O')
    return dict(n=n,h=int(h),open=sum(k.startswith(sport) for k in D)-n)
def main():
    g,_=nfl_frame();wx=weather(g);g,info=nfl_frame(wx);g=walk(g,'nfl',pd.Timestamp('2026-08-01',tz='UTC'));O,N=nfl_out()
    d,x=run('nfl',g,O,pd.Timestamp('2026-08-25'),None);rec=set(d.pid[d.up==1])
    key={p for p,e in zip(d.pid,d.date) if e>d.date.max()-pd.Timedelta(days=60)}
    G1,P1=out('nfl',g,info,d,x,lambda i,t:[[a[1],a[2]] for a in N.get(t,[]) if a[0] in key][:14],wx);R1,Z1,F1=grade('nfl',g,x,pd.Timestamp('2026-09-08',tz='UTC'));R1['live']=ledger('nfl',x)
    g,info=nba_frame();g=walk(g,'nba',pd.Timestamp('2026-03-01',tz='UTC'));U=L('nba_up')
    O={a[0] for u in U.values() for a in u['inj'] if a[3] in('Out','Doubtful')};outs=lambda i,t:[[a[1],a[3]] for a in U.get(i,{'inj':[]})['inj'] if a[2]==t]
    d,x=run('nba',g,O,pd.Timestamp('2026-04-01'),None);G2,P2=out('nba',g,info,d,x,outs,{});R2,Z2,F2=grade('nba',g,x,pd.Timestamp('2026-10-20',tz='UTC'));R2['live']=ledger('nba',x)
    json.dump(dict(built=NOW.isoformat(),games=G1+G2,players=P1+P2,rep=dict(nfl=R1,nba=R2)),open('site/data.json','w'),separators=(',',':'),default=str)
    json.dump(dict(props=Z1+Z2,games=dict(nfl=F1,nba=F2)),open('site/graded.json','w'),separators=(',',':'),default=str)
    print(len(G1),len(P1),len(G2),len(P2),{k:os.path.getsize('site/'+k) for k in os.listdir('site')})
    for q in G1+G2: print(q['sp'],q['a'],q['pa'],q['h'],q['ph'],'mk',q['mk'],'win',q['win'],'stats',q['sm'],q['wx'])
if __name__=='__main__': main()
