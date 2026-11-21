# Comparison and optimisation of urban cycling networks via safety-aware clustering — T-ITS 2026

Code and data implementing the methodology of

> M. Campero Jurado, C. Canudas-de-Wit, G. De Nunzio, *Mathematical Comparison and Optimization of Urban
> Cycling Networks via Safety-Aware Clustering* (`paper/main.tex`, `paper/T_ITS_2026.pdf`).

What the framework brings (time, transferability) and what it does not: [ADVANTAGES.md](ADVANTAGES.md).

Grenoble (6 773 nodes, reference network H), Lyon (11 857) and Strasbourg (11 417):

1. **Clustering** of Lyon and Strasbourg to |V_Grenoble| nodes with the **CC-Algorithm** (proposed) and with
   spectral **k-means** (baseline);
2. **Comparison** with Grenoble: Gromov–Wasserstein (GW) distance of the exposure measures, kernel distance;
3. **Optimisation** of DoS upgrades under a budget B = β B_max: GA on the original network (Problem 1), GA on
   the clustered network lifted back (Problem 2), for both clusterings;
4. **Transfer** of the optimised Grenoble strategy through the GW plan (Problem 3).

The conference version (clustering + comparison only) is in `../ITSC_2026` with the same library.

### Revision after the supervisor's feedback (2026-11-18)

The revised paper (`Feedback/…/main.tex`, new title *Exposure-Aware Graph Coarsening for Cycling Network
Optimization and Cross-City Strategy Transfer*) defines the exposure as a **sum**, without the 1/|A| and
1/(|Ã|+k) factors: E^orig = Σ_a φ_a f_a(w_a) d_a, E^clust = E^inter + E^intra, E_a ≥ 0 (not in [0, 1]).
The code already used these sums (change 6 below), so re-running steps 1–3 gives **identical** clusterings
and numbers (checked: `03_sweep.csv` and the four label files are bit-identical). What changed:

* **Fig. 2** (`02_toy_example.py`, `paper_toy`): the paper's 5-node toy network (same DoS, lengths, flows
  83/67/0/122/26 and layout) with flows and exposures computed by the model. The printed values (E_a2 = 731,
  Φ^clust = 298 for every k) were not produced by Eqs. (6)–(22). Partitions = CC-Algorithm output (k = 4, 3 as
  in the paper; k = 2: {v1, v2, v4}, {v3, v5}, ε_max relaxed to 1). Values in `results/02_toy_paper.csv`.
  paper_v3 shows (a) G, (b) k = 4, (c) k = 3 in one row at 0.325\textwidth; each panel is drawn at its printed
  size, so the fonts are in printed pt. The k = 2 panel (`fig02_toy_G_2`) is still generated but not shown.
* **Fig. 4**: bars and lines are E^clust/E^orig and Φ^clust/Φ^orig; the absolute E^orig, Φ^orig are in the
  panel titles (exposure is not normalised, ~10^9–10^10 with 10 000 trips).
* **Fig. 6**: only the paper's methods (GA, GA-Cluster, Transfer, each with CC and k-means); Transfer+ stays
  in `results/07_summary.csv`.
* **`paper_v2/`**: the feedback LaTeX with the regenerated figures (`paper_v2/Images/v2/`), the case-study
  text rewritten with the numbers below, the CC-Algorithm text / Algorithm 1 matching the implementation, and
  β ∈ {0.1, 0.25, 0.5, 1} %.
The numbers are not the printed ones (the notebooks' inputs were incomplete, see *Changes*); the proposed
algorithm is better than k-means in every comparison (see *Results*).

### Second revision: exposure/flow-consistent clustered model (2026-11-18, `paper_v3/`)

* **Port routing length**: d̃^intra = mean shortest-path distance between the cluster's port nodes (nodes with an inter arc).
* **Exposure length / hop multiplicity** (calibrated once on the baseline AON): ℓ_g = Σ_{a∈g} φ_a d_a / φ̃⁰_g,
  m_g = Σ_{a∈g} φ_a / φ̃⁰_g; E^clust uses ℓ_g, Φ^clust = Σ m_g φ̃_g. For DoS-homogeneous objects E^clust(w̃⁰)
  = E^orig(w⁰) up to rerouting (Theorem 3 in paper_v3). `config.CLUSTER_MODEL = "paper"` restores the old model.
* **CC stopping rule** uses the initial tolerances τ^(0); otherwise the most accurate clustering of the schedule is kept.
* **Exposure-weighted transfer** (`transfer.py`, mode `"exposure"`): maximise Σ(κ + S_g/max S) ΔẼ_g(w̃_g),
  ΔẼ_g(L) = φ̃⁰_g ℓ_g (f(w⁰_g) − f(L)), κ = `TRANSFER_FLOOR` = 0.1; greedy over L ∈ {5, 6}. Modes `"gw"` (old
  Problem 3) and `"none"` (target-only greedy) are kept as ablations in `06_transfer.csv`.
* **`paper_v3/`**: methodology text (Eqs., Theorem 3 + proof, Problem 3, Algorithms 1 and 4) and all case-study
  numbers updated; `paper_v2/` is kept as the previous version.

### Third round (2026-11-19): ranking fidelity and GW warm start (`paper_v3/`)

Nothing of steps 1-7 was changed or re-run; three steps were added (`run_all.py` steps 8, 9, 10).
* **Text**: Remark "Approximations of the clustered model" after Theorem 3 (product of averages, minimum DoS vs
  averaged length/slope, one crossing cost per cluster; all aggregation weights fixed during optimisation),
  Strengths/Limitations and Conclusion updated.
* **Step 9 `09_ranking_fidelity.py` (Fig. 9 of paper_v3, `fig10_ranking_fidelity`)**: 40 designs per budget
  evaluated on the clustered model and lifted on the original network. Kendall τ within budget CC 0.95 / 0.98
  (Lyon / Strasbourg) vs k-means 0.80 / 0.85; pairs ordered correctly 97 / 99 % vs 90 / 92 %; MAE 0.007 / 0.002
  vs 0.066 / 0.048.
* **Step 8 `08_gw_seeded_ga.py` (Fig. 10 of paper_v3, `fig11_gw_seeded_ga`)**: GA of Problem 1 initialised with
  the GW-transferred design (`ga.UpgradeProblem.genes_from_levels`, `run_ga(base=...)`). Starts at 0.69 vs 0.985
  (Lyon 0.1 %), reaches the final value of the random-population GA at generation 0 (9-14 s vs 9-14 min,
  43-79 x faster); improves the transferred design only slightly and ends above the greedy-seeded GA
  (0.684 vs 0.593 Lyon 0.1 %, at most 0.025 elsewhere).

* **Figure fonts (2026-11-19)**: all figures are drawn so that, at the width they are included in paper_v3,
  labels and titles print at 8 pt, ticks and legends at 7 pt and annotations at 6 pt
  (`plotting.print_scale(canvas_width, print_width)`, `plotting.fs(pt)`); Figs. 5, 7, 8 use one shared legend,
  Fig. 2 is one row of three panels (G, k = 4, k = 3) at 0.325\linewidth, drawn at printed size.
* **Maps (2026-11-19)**: Fig. 5 shows the original DoS, then the network in grey with the arcs of mixed-DoS
  clustered objects in magenta (k-means 164 / 203 km, CC none). Fig. 8 uses β = 1 % (`BUDGET_FIGURE`; the
  largest budget, 10.8 km upgraded in Strasbourg) and draws upgrades thick, outlined, in their new DoS colour on a
  grey network (`plotting.highlight_map`, `cluster_highlight_map`); maps are cropped to the city.
* **One file per panel (2026-11-19)**: Figs. 5–8 are saved panel by panel (`fig05_<city>_{original,kmeans,cc}`,
  `fig06_<city>`, `fig07_<city>_{exposure,runtime}`, `fig08_<city>_{a..h}`) plus one `<fig>_legend` file, each at
  its exact printed size. paper_v3 assembles them with `\subfloat`, so the panel captions are LaTeX text and
  the panels of a row line up. Fig. 8 (a), (e) have a zoom inset (400 × 400 m: 137 nodes vs 74 clusters).
  The old combined files (`fig05_clustering_maps`, `fig06_exposure_bars`, `fig07_convergence`,
  `fig08_<city>_strategies`) are no longer produced.
* **Advantages and limitations** of the framework, why the original and clustered maps look alike, and why
  mixed-DoS arcs must be avoided: see [ADVANTAGES.md](ADVANTAGES.md).

## Quick start

From the activated environment, run everything with **`python run_all.py`** (`--list` shows the steps, `--from N` resumes at step N, `--only N` runs one step), or run the steps one by one, in this order:

```bash
conda activate cycling-ecc              # environment.yml

python 01_prepare_networks.py           # CSV networks, demand, today's exposure, Fig. 1            ~30 s
python 02_toy_example.py                # toy examples (Fig. 2, ITSC Figs. 2-3)                     ~10 s
python 03_clustering.py                 # k-means vs CC, 13 values of k per city (Figs. 4-5)        ~10 min
python 04_compare_networks.py           # GW / kernel distances to Grenoble                         ~20 min
python 05_optimisation.py               # 28 GA runs (Grenoble + 2 cities x 3 methods x 4 budgets)   ~35 min (7 cores)
python 05_optimisation.py --random-init # paper-like GA from a random population (Fig. 7)           ~25 min
python 06_transfer.py                   # GW transfer of the Grenoble strategy (Problem 3)          ~30 s
python 07_figures.py                    # all figures + results/07_summary.csv                      ~2 min
python 08_gw_seeded_ga.py               # GA initialised with the GW transfer (Fig. 11)              ~30 min (7 cores)
python 09_ranking_fidelity.py           # clustered-model ranking fidelity, CC vs k-means (Fig. 10)  ~2 min
python 10_extra_figures.py              # Figs. 10-11                                                ~15 s
python tests/run_tests.py               # 23 unit tests                                             ~3 min
```

On Windows run them from an activated conda shell (scipy's ARPACK / MKL crash otherwise).
`--workers`, `--pop`, `--generations`, `--betas` change step 5. Everything is seeded.

## Folder layout

```
T_ITS_2026/
├── 01_ … 07_*.py               the steps (run in order)
├── src/cyclenet/
│   ├── config.py               ALL parameters (changes w.r.t. the paper marked CHANGE)
│   ├── network.py              original network: f(w), cyclist distance, AON flows, exposure, costs (Sec. II)
│   ├── clustered.py            clustered network G~: objects, clustered distance / demand / flows / exposure,
│   │                           object costs Pi_g, lifting (Sec. II-D/E, III-B, V-A)
│   ├── clustering.py           safety-aware adjacency + Laplacian, k-means baseline, CC-Algorithm (Alg. 1)
│   ├── compare.py              exposure measures, entropic GW, exposure kernels / graphons (Sec. IV)
│   ├── ga.py                   GA for Problems 1 and 2 (Algorithms 2-3)
│   ├── transfer.py             GW transfer, Problem 3 (Algorithm 4)
│   └── plotting.py, utils.py
├── data/raw/                   input pickles + city boundaries;  data/networks/  CSVs of step 1
├── results/                    CSV tables, partitions, GW plans, GA runs (05_runs*/), transfers (06_runs/)
├── figures/                    PNG + PDF
├── tests/run_tests.py
├── paper/                      LaTeX sources, images and PDF (moved here, unchanged)
├── paper_v2/                   revised LaTeX (feedback text + regenerated figures and numbers), main.pdf
├── paper_v3/                   second revision: consistent clustered model + exposure-weighted transfer, main.pdf
├── Feedback/                   supervisor's revised LaTeX and PDF
└── _archive_old_files/         the four notebooks that were in the folder (moved, not modified)
```

The notebooks load `*_bike_network_with_slope.pkl`, `*_node_demand_dic.pkl`, `*_sample_pairs.pkl`, which were
not in the folder; they were copied from `CODE/2024/2024/Third_project_2024/` to `data/raw/`.

## Changes to the methodology (and why)

1. **CC-Algorithm.** The notebooks' "constrained" clustering was k-means on spectral + geographic features
   with no constraint. Algorithm 1 is implemented with its hard constraints: the assignment step is a
   *constrained greedy normalised-cut contraction* on the same Laplacian (merge the two adjacent clusters with
   the largest A_rs/√(vol_r vol_s) minus λ₁ × the exposure distortion of the merge) subject to
   **DoS homogeneity** of every clustered object (max − min DoS ≤ ε_max = 0) and a diameter ≤ δ_max; when stuck
   ε_max / δ_max are relaxed; the outer loop checks |ΔE| ≤ τ_E, |ΔΦ| ≤ τ_Φ on the clustered network, tries
   the next (λ₁, δ_max) pair and relaxes the tolerances by α_relax; fallback k-means. Clusters are connected.
2. **Demand.** The notebooks' 130 OD pairs with U(0,1) weights touch ~5 % of the arcs; a gravity demand
   (150 origins × 10 destinations, same generator for the three cities) is used. `config.DEMAND = "paper130"`
   restores the notebooks' pairs.
3. **Slope.** The stored slopes are uniform in [−8, 8] % in all three cities (median 6.4 % in flat
   Strasbourg): placeholders, not used (s_a = 1; `SLOPE_SOURCE = "file"` restores them). No angles (η = 0).
4. **Budgets.** With the paper's β ∈ {1/5, …, 4/5} (notebooks: −95 % at 40 %) every method removes almost all
   the exposure: the traffic factor of DoS 1 arcs (3 926) is 4 700 × that of DoS 6, so a few km of upgrades
   suffice. β ∈ {0.1, 0.25, 0.5, 1} % spans the range of the paper's Fig. 6 (E/E0 ≈ 0.8 → 0.2).
5. **GA.** Random-key GA with a budget-greedy decoder (= repair: every design is feasible), level gene
   (DoS 5 or 6). Candidates = objects used by cyclists today or when every object is DoS 6. The reported
   designs come from a population seeded around the "exposure reduction per euro" greedy design, computed
   on each problem's own model (fair between methods): random populations never reach it in 60 generations.
   The paper-like GA (random population) is run separately for the convergence figure (Fig. 7).
6. **Clustered model.** Totals E^clust, E^orig compared (the |Ã|+k and |A| normalisations change the ratio
   by themselves); intra flow only for clusters that contain arcs (k = |V| gives G exactly, tested). Theorem 2
   holds for the OD demand (Σ q̃ = Σ q, tested), not for Σ_a φ_a, which depends on the path lengths.
7. **GW.** Each term of D scaled to [0, 1], coordinates standardised per city, top-M most exposed nodes
   (M = 200 / 400 / 800; plan at M = 400 used for the transfer), entropic GW with log-domain Sinkhorn
   (no POT); GW(Grenoble, Grenoble) = 0.055 is the entropic floor. Kernel distance = mean absolute difference
   of degree-sorted graphons (label-invariant).
8. **Transfer.** Clusters outside the GW subset receive the IDW score of their 5 nearest subset clusters;
   Problem 3 solved by rank-and-select on S_g (L − w0)/Π_g(L). **Transfer+** (proposal, not in the paper):
   S_g multiplied by the target's own cyclist flow on g (one AON on the target, no optimisation).

## Results

(Second revision, `CLUSTER_MODEL = "consistent"`, exposure-weighted transfer; `paper_v3/`.)

**Clustering (k = 6 773; Figs. 4-5)**

| | Lyon k-means | Lyon CC | Strasbourg k-means | Strasbourg CC |
|---|---|---|---|---|
| E^clust vs E^orig | −4.9 % | **+0.2 %** | +23.8 % | **−0.04 %** |
| Φ^clust vs Φ^orig | −0.5 % | +0.8 % | +4.2 % | +2.0 % |
| arcs in mixed-DoS objects | 14.3 % | **0 %** | 20.1 % | **0 %** |
| disconnected clusters | 1 070 | **0** | 874 | **0** |

Sweep k = |V| … 5 000: mean |ΔE| **0.2 % / 0.5 %** with CC vs 4.1 % / 23.7 % with k-means (max +15.8 % / +77.0 %);
mean |ΔΦ| 0.9 % / 1.0 % (max 2.0 %) vs 1.6 % / 3.4 % (max 6.9 %). CC never exceeds 1 % in Lyon; Strasbourg
first at k = 5 583 (+1.1 %).

**Comparison with Grenoble (Fig. 9)**: GW at M = 200 / 400 / 800:
CC: Lyon 0.285 / 0.297 / 0.285, **Strasbourg 0.248 / 0.224 / 0.221** → Strasbourg closer (Baromètre Vélo).
k-means: Lyon 0.264 / 0.219 / 0.215, Strasbourg 0.260 / 0.220 / 0.224 → cities indistinguishable, ranking flips at M = 400.

**Optimisation and transfer (E/E0 on the original network, Fig. 6, `results/07_summary.csv`)**

| β | 0.1 % | 0.25 % | 0.5 % | 1 % |
|---|---|---|---|---|
| Lyon GA (original network) | 0.593 | 0.410 | 0.275 | 0.152 |
| Lyon GA-Cluster (CC, lifted) | 0.596 | 0.411 | 0.280 | 0.161 |
| Lyon GA-Cluster (k-means, lifted) | 0.784 | 0.627 | 0.525 | 0.406 |
| Lyon Transfer (CC) | **0.691** | **0.438** | **0.296** | **0.159** |
| Lyon Transfer (k-means) | 0.894 | 0.784 | 0.544 | 0.405 |
| Lyon Transfer (GW only, old Problem 3) | 0.980 | 0.954 | 0.869 | 0.735 |
| Lyon Greedy (no transfer, ablation) | 0.608 | 0.417 | 0.284 | 0.158 |
| Strasbourg GA | 0.827 | 0.659 | 0.451 | 0.270 |
| Strasbourg GA-Cluster (CC) | 0.827 | 0.654 | 0.450 | 0.272 |
| Strasbourg GA-Cluster (k-means) | 0.915 | 0.784 | 0.612 | 0.465 |
| Strasbourg Transfer (CC) | **0.846** | **0.678** | **0.465** | **0.279** |
| Strasbourg Transfer (k-means) | 0.890 | 0.778 | 0.650 | 0.472 |
| Strasbourg Transfer (GW only) | 0.961 | 0.946 | 0.931 | 0.886 |
| Strasbourg Greedy (no transfer) | 0.832 | 0.659 | 0.454 | 0.272 |
| Grenoble GA (source of the transfer) | 0.714 | 0.569 | 0.401 | 0.204 |

* **GA-Cluster (CC) ≈ GA** within 0.009 in 0.4–0.6 × the time; the clustered model predicts the lifted design's
  real exposure within 0.012. k-means: 0.09–0.25 worse, its model predicts 0.250 for a design that is really 0.406.
* **Transfer (CC)** recovers 76–99 % of the GA's exposure reduction in < 1 s; Transfer (k-means) 26–72 %;
  GW-only 5–31 %. Gap to GA at β = 0.1 %: Strasbourg 0.018 vs Lyon 0.098 (consistent with GW ranking).
* Honest ablation: the target-only greedy (no source scores) is as good or slightly better; the transfer's quality
  comes from the target exposure term ΔẼ_g, whose accuracy requires CC's DoS-homogeneous objects.
* **Random-init GA (Fig. 7)**: GA-Cluster ≤ GA (or within 0.012) in 6 of 8 cases; worse for Lyon 0.25 % (0.899 vs
  0.870) and 1 % (0.769 vs 0.687); 0.40–0.63 × the time.

## Caveats

* Synthetic demand and no slopes (no OD survey / DEM for Lyon and Strasbourg).
* The greedy design is nearly optimal in this model (AON routing reacts weakly to upgrades: f^0.04), so the
  GA refines it by < 1 %; the GA-vs-GA-Cluster comparison mostly measures the fidelity of the clustered model.
* ℓ_g and m_g are calibrated once on the baseline assignment (one AON on the original network); accuracy may
  drop for designs that strongly change routes.
* GW uses the 200–800 most exposed nodes; the CC ranking is consistent for the three M.
