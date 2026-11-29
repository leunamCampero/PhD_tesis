import sys; sys.path.insert(0, __file__.rsplit("tools",1)[0])
from odmx import france
z = france.build_flows(); print(z.groupby("city").size())
g = france.fetch_geometries(); print(len(g), g.population.isna().sum())
