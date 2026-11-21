# What the framework is good for, and what it is not

Plain-language summary of the T_ITS_2026 results (paper_v3). All numbers come from `results/`
(07_summary.csv, 03_clusters_summary.csv, 04_comparison.csv, 08_gw_seeded.csv, 09_ranking.csv).
The networks are Strasbourg (11 417 nodes, 1 371 km), Lyon (11 857 nodes, 1 332 km) and Grenoble, the
source city (6 773 nodes). Lyon and Strasbourg are clustered to 6 773 clusters.

## 1. The short answer

In Fig. 8, the direct GA (b), the clustered GA lifted back (c) and the transferred Grenoble plan (d) look
alike, and their exposures are close. What each one brings:

| Method | Quality (normalized exposure, β = 1 %) | Time | Needs |
|---|---|---|---|
| **GA**: direct optimization of the original network | Strasbourg 0.270, Lyon 0.152 (reference) | 9–14 min | nothing else |
| **GA-Cluster**: optimize the clustered network, lift back | 0.272 / 0.161: the same as the GA (≤ 0.009) | **about 40 % less** (0.58–0.62 × GA) | the CC clustering (7–9 s) |
| **Transfer**: Grenoble's plan, moved by GW | 0.279 / 0.159; 76–99 % of the GA's gain over all budgets | **0.4 s** (+ GW plan 7 s–2 min, once) | an optimized source city (done once) |
| Greedy on the target only (no transfer) | 0.272 / 0.158: as good as the transfer | 0.4 s | nothing else |
| GA-Cluster or Transfer on **k-means** clusters | 0.465 / 0.406: far worse | same as above | — |

So the answer to "what is the advantage, time? transferable?" is:

* **Time.**
  * GA-Cluster gives the same plan as the GA with about 40 % less runtime.
  * The transfer gives a plan in under a second, against 9–14 min for the GA. Counting the clustering
    and the GW plan, it still costs at most about 2 min.
  * As a GA warm start, the transferred plan reaches the final quality of a GA started at random already at
    its first generation: 9–14 s instead of 9–14 min, i.e. **43–79 × faster** (Fig. 10).
* **Transferability.**
  * A city optimized once (Grenoble) gives, in under a second, a usable plan for every similar city: 76–99 %
    of the benefit of optimizing that city itself.
  * The transfer works best for the city most similar to Grenoble (Strasbourg: gap 0.018 vs 0.098 for Lyon
    at β = 0.1 %).
* **Comparability.** Every city is reduced to the same number of nodes, so cities of different size can be
  compared with one GW distance.
* **Reliability of the reduced model.** With CC clusters, the clustered model ranks upgrade plans almost
  exactly like the original network:
  * Kendall τ̄ = 0.95 (Lyon) and 0.98 (Strasbourg);
  * 97–99 % of the pairs of plans are ordered correctly (Fig. 9).
  * So a plan that looks good on the clustered network is good on the real one.

## 2. What it does not give (say it before a reviewer does)

* **No better plans than the GA.** The clustered GA and the transfer match the GA; they do not beat it.
  The advantage is time and reuse, not quality.
* **The transfer is not better than a simple target-only heuristic.**
  * A greedy ranking of the target's own exposure reductions ΔẼ_g / cost ("Greedy (no transfer)") is as
    good as the transfer, or slightly better (Lyon 0.608 vs 0.691 at β = 0.1 %).
  * Using only the GW scores, without the target exposure term, is poor: 5–31 % of the GA's gain.
  * So the GW correspondence adds a spatial preference ("upgrade where Grenoble upgraded"), but the
    exposure reduction comes from the target model.
  * This is written in the paper: abstract, introduction ("Main findings and trade-offs"), Strengths and
    Limitations, and Conclusions.
* **Modest speed-up of the clustered GA.** The number of decision variables only drops from 16 503 arcs to
  14 218 objects in Strasbourg (−14 %), and from 18 418 to 15 008 in Lyon. The 40 % runtime gain comes
  mostly from the smaller graph (−41 % nodes), on which every shortest-path computation is faster.
* **It needs a source city that is already optimized.** The transfer is only "free" when that optimization
  can be reused for several target cities.
* **Small evidence base.** Two target cities and one source city; one resolution.

## 3. Why the original and the clustered network look the same in the figures

At the scale of a whole city, Fig. 8 (a) (original) and (e) (clustered) look almost identical. **This is
intended**: the CC-Algorithm only merges nodes that

* are close: cluster diameter ≤ 150 m in Strasbourg and ≤ 400 m in Lyon;
* are joined by arcs of the same DoS.

Each clustered arc therefore lies on the original streets and keeps their DoS colour. The difference is
the **resolution**, which only shows when you zoom in:

| Strasbourg | Original | Clustered (CC) |
|---|---|---|
| nodes / clusters | 11 417 | 6 773 (−41 %) |
| arcs / clustered objects | 16 503 | 14 218 (11 133 between clusters + 3 085 inside clusters) |
| nodes in the 400 × 400 m zoom box of Fig. 8 (a), (e) | 137 | 74 clusters |

The insets added in Fig. 8 (a) and (e) show that box enlarged: about half of the nodes disappear (merged
into a cluster), while the streets and their colours stay. Fig. 2, the toy example, shows the same
mechanism in detail. If the clustered map looked very different from the original, that would mean the
clustering had lost information, which is exactly what the k-means maps of Fig. 5 show.

## 4. Why it matters that no clustered object mixes DoS levels ("mixed arcs")

A clustered object, i.e. a cluster or an arc between two clusters, gets **one** DoS: the **minimum** DoS of
the original arcs it contains (conservative choice). An arc is *mixed* when its object also contains arcs
of a different DoS. Then:

1. **The safe arcs are counted as unsafe.**
   * Example: a DoS-6 separated track joined with a DoS-1 street crossing becomes one DoS-1 object.
   * The traffic factor of DoS 1 is about **4 700 times** that of DoS 6.
   * So the exposure of the whole track is multiplied by up to 4 700.
   * With k-means, 14.3 % (Lyon, 164 km) and 20.1 % (Strasbourg, 203 km) of the arcs are mixed (Fig. 5).
   * The clustered exposure of Strasbourg is then off by +24 %, against −0.04 % with the CC-Algorithm.
   * In the toy example (Fig. 2), merging one DoS-1 and one DoS-2 arc raises the exposure from
     1.36·10⁶ to 2.49·10⁶ (+83 %).
2. **Theorem 1 no longer holds.**
   * Without mixed objects, the clustered exposure equals the original one before any upgrade.
   * Every mixed object adds an error, because its safer arcs are counted with the larger traffic factor.
3. **The clustered model misjudges upgrades, so the optimization goes wrong.**
   * Upgrading a mixed object looks very profitable on the clustered network: the whole object loses its
     DoS-1 factor.
   * On the real network, the lifting only raises the arcs that were below the new level. The benefit
     counted on the already-safe arcs never existed.
   * Example: the k-means model predicts 0.250 for a design whose true exposure in Lyon is 0.406.
   * Consequences:
     * its ranking of designs is worse (τ̄ 0.80–0.85, 8–10 % of pairs inverted);
     * the clustered GA on k-means is 0.09–0.25 worse;
     * the transfer on k-means recovers only 26–72 % of the GA's gain, instead of 76–99 %.
4. **Routes change.** An object that looks dangerous is avoided by the clustered shortest paths even
   though cyclists use it on the real network. So the flows, and therefore the exposure, shift.

In short: **no mixed arcs means that the clustered network tells the truth about safety**. This is why the
CC-Algorithm enforces DoS homogeneity as a hard constraint (ε_max = 0) and why both practical advantages
above disappear with k-means.
