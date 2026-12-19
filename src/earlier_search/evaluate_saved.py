"""Evaluate the earlier frozen recurrent policy and tree, without retraining."""
import argparse,json,pickle
from pathlib import Path
import numpy as np
from experiment import ROOT,run_episode,atomic_json,scenarios
from policy import RecurrentPolicy
from distillation import TreeSelector
REF=ROOT/'results/reference/earlier_search'
def main():
 p=argparse.ArgumentParser();p.add_argument('--quick',action='store_true');p.add_argument('--split',choices=['new_test','original_test'],default='new_test');a=p.parse_args()
 selected=json.loads((REF/'final/summary.json').read_text())['selected_run'];genome=np.load(REF/'evolution'/('run_%d'%selected)/'best_validation_genome.npy')
 with (REF/'distillation/rule_model.pkl').open('rb') as stream:tree=pickle.load(stream)
 checks=[]
 for kind in ['baseline','recurrent','tree']:
  path=REF/('baselines' if kind=='baseline' else 'final' if kind=='recurrent' else 'distillation')/(a.split+('.jsonl' if kind=='baseline' else '_paired.jsonl'))
  data=[json.loads(line) for line in path.read_text().splitlines()];ref={(r['layout'],r['trial']):r for r in data}
  tasks=scenarios(a.split);tasks=tasks[:6] if a.quick else tasks;rows=[]
  for split,layout,trial in tasks:
   selector=None if kind=='baseline' else RecurrentPolicy(genome) if kind=='recurrent' else TreeSelector(tree)
   r,_=run_episode(split,layout,trial,selector);saved=ref[(layout,trial)]
   if kind=='baseline':
    assert all(r[k]==saved[k] for k in ['success','termination','control_cycles','raw_path_px','final_x','final_y']),r
   else:assert (r['success'],r['control_cycles'],r['raw_path_px'])==(saved['policy_success'],saved['policy_cycles'],saved['policy_path_px']),(r,saved)
   rows.append(r)
  atomic_json(ROOT/'results/reruns/earlier_evaluation'/a.split/(kind+'.json'),rows);checks.append(dict(method=kind,exact_replays=len(rows)))
 atomic_json(ROOT/'results/reruns/earlier_evaluation'/a.split/'verification.json',checks);print('Earlier-search saved-policy evaluation matched:',checks)
if __name__=='__main__':main()
