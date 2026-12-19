"""Replay the two layout-185 timeouts and matched baseline journeys exactly."""
import json
from engine import ROOT,layouts,atomic_json
from diagnostics import replay
from evaluation import rowkey
REF=ROOT/'results/reference'
frozen=json.loads((REF/'frozen_candidates.json').read_text())
descs={d['name']:d for d in frozen['candidates']}
spec=next(s for s in layouts('final') if s['family']=='public_generator' and s['index']==185)
for trial in [1,3]:
 results={}
 for tag,name in [('baseline','fixed30'),('tree',frozen['primary']['simple'])]:
  saved=next(r for r in json.loads((REF/'episodes/final'/(name+'.json')).read_text()) if rowkey(r)==(spec['layout_id'],trial))
  results[tag]=replay(spec,trial,descs[name],saved)
 atomic_json(ROOT/'results/reruns/failure_replays'/('layout185_trial%d.json'%trial),dict(layout_id=spec['layout_id'],trial=trial,**results))
print('Both timeouts and both baseline arrivals matched saved outcomes.')
