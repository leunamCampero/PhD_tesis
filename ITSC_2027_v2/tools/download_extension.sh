#!/usr/bin/env bash
# Extension: all Mexican states (Census 2020 CA microdata) and all French mainland Geofabrik regions.
set -u
cd "$(dirname "$0")/.."
get() { if [ -s "$2" ]; then echo "have $2"; return; fi
  echo "get $1"; curl -sSL --retry 5 --retry-delay 10 -A "Mozilla/5.0 (research download)" -o "$2.part" "$1" && mv "$2.part" "$2"; }
I=https://www.inegi.org.mx/contenidos/programas/ccpv/2020/microdatos
for s in ags bc bcs cam coa col chs chh dgo gto gro mich mor nay oax qro qroo slp sin son tab tam ver yuc zac; do
  get "$I/Censo2020_CA_${s}_csv.zip" "data/raw_inegi/Censo2020_CA_${s}_csv.zip"; done
G=https://download.geofabrik.de/europe/france
for r in auvergne basse-normandie bourgogne champagne-ardenne franche-comte haute-normandie languedoc-roussillon \
         limousin lorraine midi-pyrenees nord-pas-de-calais picardie poitou-charentes provence-alpes-cote-d-azur; do
  get "$G/$r-latest.osm.pbf" "data/raw_osm_pbf/$r-latest.osm.pbf"; done
echo DONE
