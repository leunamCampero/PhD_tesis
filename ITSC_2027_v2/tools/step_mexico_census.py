import sys; sys.path.insert(0, __file__.rsplit("tools", 1)[0])
from odmx import mexico as M
tot, od = M.census_tables()
print(len(tot), len(od), f"{od.flow.sum():,.0f} commuters with a known municipality of work")
e = M.eod_home_work(); print("EOD", len(e), f"{e.flow.sum():,.0f} home->work trips")
