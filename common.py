import json,gzip,pandas as pd,numpy as np
L=lambda n:json.load(gzip.open(f'data/{n}.json.gz','rt'))
NBA={'Total Points':'pts','Total Rebounds':'reb','Total Assists':'ast','Total 3-Point Field Goals':'fg3','Total Steals':'stl','Total Blocks':'blk','Total Points, Rebounds, and Assists':'pra','Total Points and Rebounds':'pr','Total Points and Assists':'pa','Total Assists and Rebounds':'ra'}
NFL={k+' (incl. overtime)':v for k,v in {'Total Passing Yards':'pass_yds','Total Pass Completions':'cmp','Total Passing Attempts':'pass_att','Total Passing Touchdowns':'pass_td','Total Passing Interceptions':'ints','Total Rushing Yards':'rush_yds','Total Carries':'carries','Total Receiving Yards':'rec_yds','Total Receptions':'rec','Total Rushing Plus Receiving Yards':'rush_rec','Total Tackles Plus Assists':'tackles'}.items()}
def lines(s):
    G=L(s+'_games');P=L(s+'_props');M=NBA if s=='nba' else NFL;R=[]
    for i,v in P.items():
        for k,x in v['l'].items():
            a,t=k.split('|')
            if t not in M: continue
            a0=x[0];late=(a0[2] or '')>G[i]['date'];op=a0[3] if a0[3] is not None else np.nan
            pr=[z[1] for z in x if z[0]==a0[0]][:2]
            R.append((i,a,M[t],a0[0],op,late,pr[0] if pr else None,pr[1] if len(pr)>1 else None,G[i]['date'],G[i]['status']=='STATUS_FINAL'))
    return pd.DataFrame(R,columns='gid pid stat cur open late po pu date final'.split())
def nba_logs():
    G=L('nba_games');B=L('nba_box');R=[]
    for i,b in B.items():
        g=G[i]
        for p in b['p']: R.append([i,g['date'],g['season'],g['stype'],g['home'],g['away'],*p])
    d=pd.DataFrame(R,columns='gid date season stype home away pid name pos team start min pts reb ast fg3 stl blk tov fga fta fg3a oreb'.split())
    d['pra']=d.pts+d.reb+d.ast;d['pr']=d.pts+d.reb;d['pa']=d.pts+d.ast;d['ra']=d.reb+d.ast
    d['opp']=np.where(d.team==d.home,d.away,d.home);d['ishome']=(d.team==d.home).astype(int)
    d['date']=pd.to_datetime(d.date);return d[d['min']>0].sort_values('date').reset_index(drop=True)
def nfl_logs():
    s=pd.concat([pd.read_csv(f'data/stats_player_week_{y}.csv',low_memory=False) for y in(2024,2025,2026)])
    g=pd.read_csv('data/games.csv',low_memory=False)[['game_id','espn','gameday','gametime','home_team','roof','temp','wind','spread_line','total_line','away_rest','home_rest']]
    r=pd.concat([pd.read_csv(f'data/roster_weekly_{y}.csv',low_memory=False,usecols=['gsis_id','espn_id','headshot_url']) for y in(2024,2025,2026)]).dropna(subset=['gsis_id','espn_id']).drop_duplicates('gsis_id',keep='last')
    d=s.merge(g,on='game_id').merge(r[['gsis_id','espn_id']],left_on='player_id',right_on='gsis_id',how='left')
    d['pid']=d.espn_id.map(lambda x:str(int(float(x))) if pd.notna(x) else None);d['gid']=d.espn.map(lambda x:str(int(x)) if pd.notna(x) else None)
    d['tackles']=d.def_tackles_solo.fillna(0)+d.def_tackle_assists.fillna(0)
    d=d.rename(columns=dict(passing_yards='pass_yds',completions='cmp',attempts='pass_att',passing_tds='pass_td',passing_interceptions='ints',rushing_yards='rush_yds',receiving_yards='rec_yds',receptions='rec',opponent_team='opp',player_display_name='name'))
    d['rush_rec']=d.rush_yds+d.rec_yds;d['ishome']=(d.team==d.home_team).astype(int);d['date']=pd.to_datetime(d.gameday)
    return d.sort_values('date').reset_index(drop=True)
