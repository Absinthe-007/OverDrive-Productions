# OverDrive Productions
NFL and NBA projected winners, scores, spreads, totals and player props, with weekly graded accuracy.

- `fetch.py` pulls schedules, box scores, injuries and DraftKings lines (ESPN), NFL stats (nflverse).
- `games_model.py` and `props_model.py` make the projections; `build.py` adds the forecast (Open-Meteo), saves and grades picks, and writes `site/`.
- `data/ledger.json` holds every pick saved before its game started. Don't delete it: it is the live record.
- The **Update picks** workflow runs every day at 9:07 AM and 4:37 PM Central, or on demand from the Actions tab. It places no bets and needs no keys or accounts.

Live site: https://absinthe-007.github.io/OverDrive-Productions/ (redeployed after every update).

The season years and start dates are written into `fetch.py`, `common.py` and `build.py` and need changing for the next season.
