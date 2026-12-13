import sys; sys.path.insert(0, __file__.rsplit("tools", 1)[0])
from odmx import mexico
tot, od = mexico.census_tables(all_states=True)
print(len(tot), "municipalities", f"{tot.population.sum():,.0f} inhabitants", f"{tot.employed.sum():,.0f} employed")
