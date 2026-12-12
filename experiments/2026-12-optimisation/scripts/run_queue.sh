#!/bin/bash
# Runs the remaining searches one after another once RF stage 1 has finished (shares the 4 CPUs fairly).
cd "$(dirname "$0")"
while pgrep -f "11_rf_search.py 1" >/dev/null; do sleep 15; done
python3 11_rf_search.py 2 > ../results/rf_stage2.log 2>&1
python3 12_hgb.py > ../results/hgb.log 2>&1
python3 13_gam.py 2>&1 | grep -v -i warn > ../results/gam.log
echo QUEUE_DONE >> ../results/gam.log
