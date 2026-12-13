# ITSC 2027 (v2) — Commuting OD matrices for Mexican cities from OpenStreetMap and the census

Mexico has very few origin–destination (OD) matrices. This project trains OD models where the matrix is
known and tests them on Mexican metros never used for training. The inputs are only the census and
OpenStreetMap. The data are:
* **59 French urban areas**, from the INSEE 2023 commuting flows;
* **27 Mexican metros**, from the INEGI Census 2020 municipal commuting matrix, all 32 states.

The split was frozen before any model ran:
* **training:** 49 French areas and 16 Mexican metros;
* **test:** 10 French areas and 11 Mexican metros.

The first (pilot) study, with 11 French areas and 5 Mexican metros, is kept as a secondary result.

```
France (OD known)            Mexico (OD unknown)
INSEE flows + census + OSM   census O_i + OSM
          │ train                    │ apply
          ▼                          ▼
  harmonised features ─ coverage check ─ multi-scale training ─ model ─► predicted OD
                                                                         │
                                         graded against Census 2020 and EOD 2017
```

## Main results: 59 French areas, 27 Mexican metros

Both data sources are national, so the study was repeated on **every** area that satisfies one fixed rule:
* **France:** 59 areas (6,410 communes).
* **Mexico:** 27 metros (379 municipalities).

The split was frozen in `results/split_ext.json` before any model ran:
* **training:** 49 French areas and 16 Mexican metros, including the 16 original areas;
* **test:** 10 French areas and 11 Mexican metros.

The final version of our model (SF-DC v3 = variant `v3d`) was chosen by 4-fold cross-validation over the 16 Mexican
**training** metros only. It differs from Part 1 in two ways:
* zones enter with their absolute size;
* half of the training steps are drawn from Mexican metros.

| Experiment | trained on | tested on | Ours (SF-DC v3) CPC / between zones | best competitor |
|---|---|---|---|---|
| E1 | 49 FR | 10 FR | 0.830 / 0.751 | Deep Gravity + multi-scale 0.837 / 0.767 |
| E2 | 49 FR | 11 MX | 0.834 / **0.586** | GBM **0.911** / 0.572 |
| **E3 (main)** | 49 FR + 16 MX | 11 MX | **0.961 / 0.832** | GBM + multi-scale 0.921, Deep Gravity + multi-scale 0.626 between |
| E4 | 16 MX | 11 MX | **0.963 / 0.838** | Deep Gravity 0.933 / 0.577 |
| E4 | 16 MX | 10 FR | 0.663 / 0.566 | Gravity **0.749 / 0.636** |

In E3, ours is the best model on 10 of the 11 Mexican test metros; the exception is San Luis Potosí. Without Mexican
training data (E2), GBM is better on all flows.

To reproduce:

```bash
python tools/select_france_areas.py && python tools/step_france_ext.py      # areas_ext.json, flows, zones
python tools/step_mexico_census_all.py && python tools/probe_mx_admin_all.py && python tools/select_mexico_metros.py
python tools/make_split.py
python tools/step_osm_ext.py FR ; python tools/step_osm_ext.py MX           # OSM features (hours)
python tools/run_ext.py dev variants=v1 tag=_v1   # ... one per variant, plus variants=none models=... tag=_base
python tools/run_ext.py select
python tools/run_ext.py E1 ; python tools/run_ext.py E2 ; python tools/run_ext.py E3 ; python tools/run_ext.py E4
python tools/report_ext.py                        # figures 12-16, values.tex, paper/tables/tab_ext.tex
```
Raw data: `bash tools/download_extension.sh` (all 32 INEGI state files and 14 more Geofabrik regions).
Slides: `slides/ext_data.tex`, `slides/ext_results.tex` (main study) and `slides/pilot_appendix.tex`. Paper: `paper/results_main.tex` and `paper/pilot_section.tex`.

## Pilot study results: 11 French areas, 5 Mexican metros (mean CPC = share of commuters predicted correctly; 1 = perfect)

| Model | France LOCO | Mexico, census (zero-shot) | between municipalities | EOD 2017, between |
|---|---|---|---|---|
| Radiation | 0.534 | 0.557 | 0.406 | 0.478 |
| Gravity | 0.771 | 0.548 | 0.496 | 0.578 |
| GAT (graph attention) | 0.742 | 0.373 | 0.379 | 0.581 |
| Deep Gravity | 0.838 | 0.586 | 0.528 | 0.662 |
| Deep Gravity + multi-scale training | 0.840 | 0.625 | 0.547 | **0.684** |
| GBM | 0.800 | 0.763 | 0.603 | 0.649 |
| GBM + multi-scale training | 0.820 | **0.853** | **0.697** | 0.639 |
| **SF-DC (ours)** | **0.854** | 0.686 | 0.569 | 0.587 |

How to read this:

* **France.** Our scale-free destination-choice model (SF-DC) is the most accurate. It is the best
  model in 8 of the 11 held-out cities.
* **Mexico, models trained in France only.** SF-DC beats Deep Gravity, GAT, gravity and radiation, but
  not gradient boosting. The best Mexican result comes from GBM trained with our **multi-scale training**,
  which adds 9 points (0.763 → 0.853).
* **Why.** 73 % of Mexican workers work in their own (very large) municipality, against 40 % in France.
  SF-DC describes zones *relative* to their city, so it cannot see absolute zone size. It
  under-predicts the stayers by 28 points.
* **With Mexican data.** Adding the other 4 Mexican metros to training improves every learned model.

## How the comparison was kept fair

* Every model gets the same inputs (census workers $O_i$, population, OSM features, distances).
* Every design choice was made with French leave-one-city-out, evaluated on communes and on a coarse
  "Mexico-like" zoning of the held-out area. The selection rule was fixed in advance.
* The Mexican matrices were used only as test sets, with one exception. A first version (v1, trained on
  communes only) was evaluated in Mexico before the coarse validation was added. Its weakness on the
  own-municipality share is what led us to add that validation. v1 is reported as an ablation (Mexico CPC
  0.685, against 0.686 for the final model).
* The two strongest baselines were given the same multi-scale training.

## Quick start

```bash
conda activate Bikes           # geopandas, pyogrio (GDAL), osmnx, scikit-learn, torch, nbclient
python run_all.py --list
bash tools/download_raw.sh     # 3.5 GB: Geofabrik extracts + INEGI microdata
python run_all.py --from france
```

On Windows without an activated shell, use
`powershell -ExecutionPolicy Bypass -File tools/run_in_env.ps1 python run_all.py`. The runner sets GDAL_DATA
and KMP_DUPLICATE_LIB_OK, which is needed because torch and scikit-learn ship two OpenMP runtimes. Training is
single-threaded per process, and the `models` step is much faster when its commands run in parallel.

| Notebook | Question |
|---|---|
| `01_data_france_mexico` | What do we know in each country, and how different are they (zone size, OSM coverage)? |
| `02_france_benchmark` | Leave-one-city-out in France, ablation, coarse-zone (Mexico-like) design selection |
| `03_transfer_to_mexico` | Zero-shot transfer, EOD 2017, leave-one-metro-out, summary table |
| `04_mexico_maps` | Maps of observed and predicted flows (Guadalajara, Monterrey, Valle de México), distances, uncertainty |

## Layout

```
ITSC_2027_v2/
├── Papers/      the 6 reference papers
├── data/        see data/README.md (sources, dates, licences); raw_* folders are not in git
├── odmx/        config, france, mexico, mx_metros, osm_features, dataset, models, metrics, experiments,
│                figures, plotting (LaTeX fonts), report (numbers → values.tex)
├── tools/       download, data steps, run_experiments.py, notebook generator / executor, Windows runner
├── notebooks/   01–04
├── results/     metrics CSV (one file per model group), predictions/*.npz, values.json
├── figures/     fig02–fig11 (PDF + PNG)
├── paper/       od_mexico_methodology.tex (IEEE; abstract, introduction and conclusion left to the authors)
└── slides/      od_mexico_slides.tex (Beamer)
```

## Limitations

* The scale is municipal. Below the municipality (AGEB) needs another validation source, such as the EOD
  districts, whose boundaries are not in the open-data package.
* $O_i$ is taken from the observed matrix, as in Deep Gravity. In practice it comes from census employed
  residents.
* OSM is thin in Mexico. DENUE (+ SIRENE in France) would be better destination data.
* The seed-ensemble band is not calibrated: it covers 9 % of the large census flows.
* Deep Gravity is smaller than the original. GAT and the multi-scale baselines were not run
  leave-one-metro-out.
* The five Mexican metros have now been seen, so any further model change must be tested on new metros
  (León, Querétaro, Mérida, …).
