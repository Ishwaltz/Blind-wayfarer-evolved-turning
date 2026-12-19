"""Replay frozen tree trials to audit decision counts; never fit or select a policy."""
import argparse, csv, gzip, json, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from engine import ROOT, layouts, run_episode, seed_for, atomic_json
from evaluation import descriptor_policy

FIELDS=['success','destination_success','termination','control_cycles','raw_path_px','final_x','final_y','turn_counter']

def job(args):
    spec, trial, descriptor = args
    records=[]; holder={}
    policy=descriptor_policy(descriptor,seed_for('random-policy',descriptor['name'],spec['layout_id'],trial))
    class RecordingPolicy:
        def choose(self,history):
            angle=policy.choose(history)
            agent=holder['agent'];r=history[-1]
            records.append(dict(layout_id=spec['layout_id'],trial=trial,cycle=agent.sim._cycle,
                first=int(r[7]),angle=int(angle),elapsed_cycles=int(r[3]),forward_cycles=int(r[2]),
                x=agent.sim.robot_x,y=agent.sim.robot_y,heading=agent.sim.robot_angle))
            return angle
    def capture(agent,collision):holder['agent']=agent
    row=run_episode(spec,trial,RecordingPolicy(),capture)
    return row,records

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    root=ROOT/'results/reference';frozen=json.loads((root/'frozen_candidates.json').read_text())
    desc=next(d for d in frozen['candidates'] if d['name']==frozen['primary']['simple'])
    reference={(r['layout_id'],r['trial']):r for r in json.loads((root/'episodes/final'/(desc['name']+'.json')).read_text())}
    specs=layouts('final')
    if any(not (ROOT/'results/environments'/s['layout_id']/'metadata.json').exists() for s in specs):raise SystemExit('Install frozen inputs with download_assets.py first.')
    output=ROOT/'results/reruns/turn_audit';output.mkdir(parents=True,exist_ok=True)
    counts=Counter();start=time.perf_counter();checked=0
    with gzip.open(output/'decisions.csv.gz','wt',newline='') as stream, ProcessPoolExecutor(max_workers=args.workers) as pool:
        writer=None
        for row,records in pool.map(job,[(s,t,desc) for s in specs for t in range(4)],chunksize=4):
            saved=reference[(row['layout_id'],row['trial'])]
            assert all(row[f]==saved[f] for f in FIELDS),(row,saved)
            if records and writer is None:writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader()
            writer.writerows(records)
            for r in records:
                counts['first' if r['first'] else 'repeat']+=1
                counts['first_below30']+=int(r['first'] and r['angle']<30)
                counts['repeat_above30']+=int(not r['first'] and r['angle']>30)
            checked+=1
            if checked%500==0:print(checked,'exact replays',flush=True)
    atomic_json(output/'verification.json',dict(replayed_trials=checked,counts=dict(counts),elapsed_seconds=time.perf_counter()-start,
        expected=dict(first=66111,repeat=43418,first_below30=62302,repeat_above30=43418),
        matched=dict(counts)==dict(first=66111,repeat=43418,first_below30=62302,repeat_above30=43418),training_rerun=False))
    print(dict(counts))
if __name__=='__main__':main()
