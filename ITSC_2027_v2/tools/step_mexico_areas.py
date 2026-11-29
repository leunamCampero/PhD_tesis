import sys; sys.path.insert(0, __file__.rsplit("tools", 1)[0])
from odmx import mexico as M
g, fl = M.build_areas()
print(g.groupby("city").agg(n=("code", "size"), pop=("population", "sum"), workers=("workers", "sum")))
for c, s in g.groupby("city"): print(c, s.name.tolist()[:80])
