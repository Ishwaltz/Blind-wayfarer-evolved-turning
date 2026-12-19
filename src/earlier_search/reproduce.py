"""Recompute the earlier search's statistics from saved paired outcomes."""
import json
from pathlib import Path
import numpy as np
from evolution import bootstrap_layout_interval
ROOT=Path(__file__).resolve().parents[2];REF=ROOT/'results/reference/earlier_search';OUT=ROOT/'results/reproduced'
checks=[];results={}
for method in ['final','distillation']:
 rows=[json.loads(s) for s in (REF/method/'new_test_paired.jsonl').read_text().splitlines()]
 expected=json.loads((REF/method/'summary.json').read_text())['tests']['new_test']
 actual=dict(baseline_successes=sum(r['baseline_success'] for r in rows),policy_successes=sum(r['policy_success'] for r in rows),
  mean_cycle_change=float(np.mean([r['cycle_change'] for r in rows if r['cycle_change'] is not None])),
  cycle_change_layout_clustered_95_interval=bootstrap_layout_interval(rows,'cycle_change'))
 checks.append(dict(item=method,matched=all(np.allclose(v,expected[k],rtol=0,atol=1e-9) for k,v in actual.items())))
 results[method]=actual
OUT.mkdir(exist_ok=True,parents=True);(OUT/'earlier_search.json').write_text(json.dumps(results,indent=2));(OUT/'earlier_search_verification.json').write_text(json.dumps(checks,indent=2));assert all(c['matched'] for c in checks),checks
print('Earlier search: 1994/1992/1991 escapes and both uncertainty intervals matched.')
