# Data — every input of the OD study

Downloaded on **2026-11-29**. Large raw files are **not in git**; `tools/download_raw.sh` fetches them again.
The code that reads each file is in `odmx/france.py`, `odmx/mexico.py` and `odmx/osm_features.py`.

## France (training and benchmark)

| File | Source | What it is / how it is used |
|---|---|---|
| `../../base-flux-mobilite-domicile-lieu-travail-2023.csv` (outside the project, 55 MB) | **INSEE**, *Mobilités professionnelles 2023: déplacements domicile – lieu de travail* (base flux), https://www.insee.fr/fr/statistiques (search "base flux mobilité domicile lieu de travail 2023") | employed residents 15+ of commune *o* who work in commune *d* (all modes, including people working at home). **Ground truth OD.** |
| `France/insee_flows_2023_study_areas.csv` | built from the file above by `france.build_flows` | the flows inside the 11 study areas |
| `France/zones_france.gpkg` (+ `_unpruned`, `_attributes.csv`) | **geo.api.gouv.fr** (communes and Paris/Lyon arrondissements: contour, legal population) | zones of the 11 areas: core + communes sending ≥ 15 % of their workers to the core, contiguous, inside the downloaded OSM region |
| `France/geoapi_communes_raw.geojson` | geo.api.gouv.fr, raw answer | cache |

## Mexico (test)

| File | Source | What it is / how it is used |
|---|---|---|
| `raw_inegi/Censo2020_CA_{cdmx,mex,hgo,jal,nl,pue,tla}_csv.zip` | **INEGI, Censo de Población y Vivienda 2020, cuestionario ampliado, microdatos** (https://www.inegi.org.mx/programas/ccpv/2020/#microdatos) | person records with expansion factor `FACTOR`, activity `CONACT`, municipality of work `ENT_PAIS_TRAB`/`MUN_TRAB` |
| `Mexico/census2020_commuting_od_municipal.csv`, `census2020_municipal_totals.csv` | built by `mexico.census_tables` | municipal commuting OD (expanded) and population / employed residents per municipality. **Ground truth OD.** |
| `raw_inegi/eod_2017_csv.zip` | **INEGI, Encuesta Origen-Destino en Hogares de la ZMVM 2017**, open data (https://www.inegi.org.mx/programas/eod/2017/) | trip table `tviaje` (origin/destination municipality and district, purpose, expansion factor) |
| `Mexico/eod2017_home_work_od_municipal.csv` | built by `mexico.eod_home_work` | weekday trips from home (`p5_6`=01) to work (`p5_13`=02), expanded. **Second, independent ground truth** for the Valle de México |
| `Mexico/osm_admin_4_6_central_mexico.gpkg` | OSM (Geofabrik Mexico extract), `boundary=administrative`, admin levels 4 and 6 | municipal boundaries, matched to INEGI codes with the `INEGI:MUNID` tag |
| `Mexico/overpass_missing_municipalities.gpkg` | OSM via the Overpass API (maps.mail.ru mirror) | 5 municipalities of the Valle de México whose relation is not closed in the extract (Jaltenco, Otumba, San Martín de las Pirámides, Tlalnepantla de Baz, Tultitlán) |
| `Mexico/zones_mexico.gpkg`, `flows_mexico_census2020.csv` | built by `mexico.build_areas` | the 5 metropolitan zones (official SEDATU–CONAPO–INEGI 2020 delimitation, municipality lists in `odmx/mx_metros.py`) |

## OpenStreetMap (both countries, same rules)

| File | Source | Use |
|---|---|---|
| `raw_osm_pbf/*.osm.pbf` | **Geofabrik** extracts, https://download.geofabrik.de (France: rhone-alpes, ile-de-france, aquitaine, pays-de-la-loire, bretagne, alsace, centre; Mexico) © OpenStreetMap contributors, ODbL | read with GDAL (`osmconf_odmx.ini`) |
| `osm_features/objects_<area>.csv.gz` (not in git) | built by `osm_features.extract` | one row per POI / building / land-use polygon / road segment: class, x, y, size |
| `osm_features/zone_features_<area>.csv` | built by `osm_features.aggregate` | features per zone (counts, areas, km) + building-weighted centroid |

## Listed in the proposal but not used (and why)

* **INEGI Intercensal 2015, SCITEL, DENUE**: DENUE (business locations with employment size) would be a
  better job proxy than OSM, but it has no French equivalent with the same definition in our pipeline;
  using it would break the "same inputs in both countries" rule. It is the first extension to test
  (France: SIRENE).
* **IMEPLAN EOD 2023 Guadalajara**: only reports are public; trip-level microdata could not be confirmed.
* **ECOBICI / MiBici** bike-share trips: station-to-station, not representative of commuting.
* **INEGI EOD 2017 districts (194)**: the district boundaries are not in the open-data package, so the
  Valle de México is studied at municipal level.

**Licences.** INSEE, geo.api.gouv.fr: Licence Ouverte 2.0. INEGI: *Términos de libre uso de la información
del INEGI*. OSM: ODbL (© OpenStreetMap contributors).
