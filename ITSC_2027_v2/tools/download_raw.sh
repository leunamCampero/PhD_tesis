#!/usr/bin/env bash
# Downloads the large raw inputs (not in git). Usage: bash tools/download_raw.sh   (from ITSC_2027_v2/)
set -u
cd "$(dirname "$0")/.."
get() { # url dest
  if [ -s "$2" ]; then echo "have $2"; return; fi
  echo "get $1"; curl -sSL --retry 5 --retry-delay 10 -A "Mozilla/5.0 (research download)" -o "$2.part" "$1" && mv "$2.part" "$2"
}
G=https://download.geofabrik.de
for r in rhone-alpes ile-de-france aquitaine pays-de-la-loire bretagne alsace centre; do
  get "$G/europe/france/$r-latest.osm.pbf" "data/raw_osm_pbf/$r-latest.osm.pbf"; done
get "$G/north-america/mexico-latest.osm.pbf" data/raw_osm_pbf/mexico-latest.osm.pbf
I=https://www.inegi.org.mx/contenidos/programas
get "$I/eod/2017/datosabiertos/eod_2017_csv.zip" data/raw_inegi/eod_2017_csv.zip
for s in cdmx mex hgo jal nl pue tlax; do
  get "$I/ccpv/2020/microdatos/Censo2020_CA_${s}_csv.zip" "data/raw_inegi/Censo2020_CA_${s}_csv.zip"; done
echo DONE
