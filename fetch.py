"""Incremental data pull (ESPN + nflverse + Open-Meteo). Cached in data/; finished games are never re-fetched."""
import json,os,sys,time,gzip,datetime as dt,urllib.request as u
from concurrent.futures import ThreadPoolExecutor
os.makedirs('data',exist_ok=True)
S='https://site.api.espn.com/apis/site/v2/sports/';C='https://sports.core.api.espn.com/v2/sports/'
NOW=dt.datetime.now(dt.timezone.utc)
def get(x,tries=4,raw=False):
    for k in range(tries):
        try:
            b=u.urlopen(u.Request(x,headers={'User-Agent':'Mozilla/5.0'}),timeout=40).read()
            return b if raw else json.loads(b)
        except Exception as e:
            if '404' in str(e): return None
            time.sleep(1.5*(k+1))
    return None
def load(n):
    p=f'data/{n}.json.gz'
    return json.load(gzip.open(p,'rt')) if os.path.exists(p) else {}
def save(n,o):
    with gzip.open(f'data/{n}.json.gz','wt') as f: json.dump(o,f,separators=(',',':'))
def par(f,xs,n=8):
    with ThreadPoolExecutor(n) as ex: return list(ex.map(f,xs))
def num(x):
    try: return float(x)
    except: return None
def parse_ev(e):
    c=e['competitions'][0];t={z['homeAway']:z for z in c['competitors']};v=c.get('venue') or {}
    o=next((q for q in c.get('odds',[]) if q),None)
    return dict(id=e['id'],date=e['date'],stype=e['season']['type'],season=e['season']['year'],week=(e.get('week') or {}).get('number'),
      status=e['status']['type']['name'],neutral=c.get('neutralSite',False),venue=v.get('fullName'),city=(v.get('address') or {}).get('city'),indoor=v.get('indoor'),
      home=t['home']['team']['abbreviation'],away=t['away']['team']['abbreviation'],hs=num(t['home'].get('score')),as_=num(t['away'].get('score')),
      ot=(e['status'].get('period') or 0)>4,spread=(o or {}).get('spread'),total=(o or {}).get('overUnder'),note=((c.get('notes') or [{}])[0] or {}).get('headline'))
def nba_sched():
    G=load('nba_games');done=load('nba_days');ds=[]
    for y0 in (2024,2025,2026):
        d=dt.date(y0,10,20);end=dt.date(y0+1,6,25)
        while d<=end and d<=NOW.date()+dt.timedelta(days=5): ds.append(d);d+=dt.timedelta(days=1)
    need=[d for d in ds if d.isoformat() not in done]
    for d,r in zip(need,par(lambda d:get(S+f'basketball/nba/scoreboard?dates={d:%Y%m%d}'),need)):
        if r is None: continue
        ev=[parse_ev(e) for e in r['events']]
        for e in ev: G[e['id']]=e
        if d<NOW.date()-dt.timedelta(days=1): done[d.isoformat()]=1
    save('nba_games',G);save('nba_days',done);return G
def summ(i):
    s=get(S+f'basketball/nba/summary?event={i}')
    if not s: return None
    P=[]
    for t in (s.get('boxscore') or {}).get('players',[]):
        if not t.get('statistics'): continue
        q=t['statistics'][0];n=q['names']
        for a in q['athletes']:
            if a.get('didNotPlay') or not a.get('stats'): continue
            z=dict(zip(n,a['stats']));m=lambda k:(z.get(k) or '0-0').split('-')
            P.append([a['athlete']['id'],a['athlete']['displayName'],(a['athlete'].get('position') or {}).get('abbreviation'),t['team']['abbreviation'],int(a.get('starter',False)),
             num(z['MIN']) or 0,num(z['PTS']),num(z['REB']),num(z['AST']),num(m('3PT')[0]),num(z['STL']),num(z['BLK']),num(z['TO']),num(m('FG')[1]),num(m('FT')[1]),num(m('3PT')[1]),num(z['OREB'])])
    pc=(s.get('pickcenter') or [{}])[0]
    inj=[[a['athlete']['id'],a['athlete']['displayName'],t['team']['abbreviation'],a.get('status')] for t in s.get('injuries',[]) for a in t.get('injuries',[])]
    return dict(p=P,spread=pc.get('spread'),total=pc.get('overUnder'),inj=inj)
def nba_box(G):
    B=load('nba_box')
    need=[i for i,g in G.items() if g['status']=='STATUS_FINAL' and g['stype'] in(2,3,5) and g['season']>=2026 and i not in B]
    for i,r in zip(need,par(summ,need)):
        if r: r.pop('inj');B[i]=r
    save('nba_box',B)
    up=[i for i,g in G.items() if g['status']=='STATUS_SCHEDULED' and g['date'][:10]<=(NOW+dt.timedelta(days=4)).date().isoformat()]
    I={i:r for i,r in zip(up,par(summ,up)) if r};save('nba_up',I);return B
def props(sp,i):
    out={};pg=1
    while True:
        r=get(C+f'{sp}/events/{i}/competitions/{i}/odds/100/propBets?limit=1000&page={pg}')
        if not r: break
        for q in r['items']:
            if 'athlete' not in q: continue
            a=q['athlete']['$ref'].split('/athletes/')[1].split('?')[0];v=((q.get('current') or {}).get('target') or {}).get('value')
            if v is None or 'Quarter' in q['type']['name'] or 'Half' in q['type']['name'] or 'Milestones' in q['type']['name'] or 'Longest' in q['type']['name']: continue
            od=q.get('odds') or {}
            out.setdefault(a+'|'+q['type']['name'],[]).append([v,(od.get('american') or {}).get('value') if isinstance(od.get('american'),dict) else od.get('american'),q.get('lastUpdated'),((q.get('open') or {}).get('target') or {}).get('value')])
        if pg>=r.get('pageCount',1): break
        pg+=1
    return out
def all_props(name,sp,G,season):
    P=load(name+'_props')
    ids=[i for i,g in G.items() if g['season']>=season and g['stype'] in(2,3,5) and g['date'][:10]<=(NOW+dt.timedelta(days=6)).date().isoformat() and not(i in P and P[i].get('final'))]
    for i,r in zip(ids,par(lambda i:props(sp,i),ids)): P[i]=dict(final=G[i]['status']=='STATUS_FINAL',l=r)
    save(name+'_props',P);return P
def nfl_sched():
    G=load('nfl_games');T=[(y,2,w) for y in(2025,2026) for w in range(1,19)]+[(y,3,w) for y in(2025,2026) for w in(1,2,3,5)]
    cur=lambda y,t,w:[g for g in G.values() if g['season']==y and g['stype']==t and g['week']==w]
    need=[k for k in T if not cur(*k) or any(g['status']!='STATUS_FINAL' for g in cur(*k))]
    for r in par(lambda k:get(S+f'football/nfl/scoreboard?dates={k[0]}&seasontype={k[1]}&week={k[2]}'),need):
        for e in (r or {}).get('events',[]): x=parse_ev(e);G[x['id']]=x
    save('nfl_games',G);return G
if __name__=='__main__':
    R='https://github.com/nflverse/nflverse-data/releases/download/'
    fs=[('games.csv','https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv')]
    for y in(2024,2025,2026): fs+=[(f'stats_player_week_{y}.csv',R+f'stats_player/stats_player_week_{y}.csv'),(f'roster_weekly_{y}.csv',R+f'weekly_rosters/roster_weekly_{y}.csv'),(f'injuries_{y}.csv',R+f'injuries/injuries_{y}.csv')]
    for n,x in fs:
        if os.path.exists('data/'+n) and '2026' not in n and n!='games.csv': continue
        b=get(x,raw=True)
        if b: open('data/'+n,'wb').write(b)
    G=nba_sched();print('nba games',len(G),flush=True)
    B=nba_box(G);print('nba box',len(B),flush=True)
    F=nfl_sched();print('nfl games',len(F),flush=True)
    P=all_props('nfl','football/leagues/nfl',F,2025);print('nfl props',sum(len(v['l']) for v in P.values()),flush=True)
    P=all_props('nba','basketball/leagues/nba',G,2026);print('nba props',sum(len(v['l']) for v in P.values()),flush=True)
    inj=get(S+'football/nfl/injuries');save('nfl_inj',inj or {})
