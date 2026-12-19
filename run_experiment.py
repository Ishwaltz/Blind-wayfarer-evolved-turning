"""Evaluate frozen policies or explicitly reproduce the full evolutionary search."""
import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--quick',action='store_true')
    mode.add_argument('--full',action='store_true',help='Full original training, selection and evaluation protocol.')
    mode.add_argument('--evaluate',action='store_true',help='Evaluate saved policies without training.')
    mode.add_argument('--train',action='store_true',help='Alias of --full; includes final evaluation.')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--split',choices=['final','legacy','information_confirmation'],default='final')
    args=parser.parse_args()
    from engine import CONFIG,RESULTS,Constant,run_episode,layouts,atomic_json
    from evaluation import descriptor_policy,descriptor_job,seed_for
    from upstream import ensure_upstream
    ensure_upstream()
    # Exact saved raster data are installed into an ignored runtime cache.
    if args.quick:
        for source in (ROOT/'data/demo').iterdir():
            if source.is_dir():shutil.copytree(source,RESULTS/'environments'/source.name,dirs_exist_ok=True)
    if args.full or args.train:
        from run_full import Pipeline
        Pipeline('reruns/training',args.workers,False).run()
        return
    frozen=json.loads((ROOT/'results/reference/frozen_candidates.json').read_text())
    if args.split=='information_confirmation':
        frozen=json.loads((ROOT/'results/reference/information_confirmation_frozen.json').read_text())
        frozen['candidates'].append(dict(name='fixed30',kind='constant',angle=30))
    candidates=frozen['candidates']
    scenarios=layouts(args.split)
    if args.quick:
        selected=set(frozen.get('primary',{}).get(k) for k in ['learned','simple','recurrent'])|{'fixed30'}
        candidates=[d for d in candidates if d['name'] in selected]
        scenarios=[s for s in scenarios if s['index']==0 or (s['family']=='public_generator' and s['index']==185)]
    else:
        missing=[s['layout_id'] for s in scenarios if not (RESULTS/'environments'/s['layout_id']/'metadata.json').exists()]
        if missing:raise SystemExit('Download the frozen environments first: python download_assets.py')
    trials=[0] if args.quick else list(range(CONFIG['splits'][args.split]['trials']))
    output=RESULTS/'reruns'/('quick' if args.quick else 'evaluation')/args.split
    output.mkdir(parents=True,exist_ok=True)
    checks=[];start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for descriptor in candidates:
            expected=json.loads((ROOT/'results/reference/episodes'/args.split/(descriptor['name']+'.json')).read_text())
            reference={(r['layout_id'],r['trial']):r for r in expected}
            data=[r for batch in pool.map(descriptor_job,[(s,trials,descriptor) for s in scenarios]) for r in batch]
            for row in data:
                saved=reference[(row['layout_id'],row['trial'])]
                for field in ['success','destination_success','termination','control_cycles','raw_path_px','final_x','final_y','turn_counter']:
                    if row[field]!=saved[field]:raise AssertionError((descriptor['name'],row['layout_id'],row['trial'],field,row[field],saved[field]))
            atomic_json(output/(descriptor['name']+'.json'),data)
            checks.append(dict(policy=descriptor['name'],exact_saved_replays=len(data)))
            print(f"{descriptor['name']}: {len(data)} exact saved replays",flush=True)
    if args.quick:
        for spec in scenarios:
            original=run_episode(spec,0,original=True)
            wrapped=run_episode(spec,0,Constant(30))
            for field in ['success','destination_success','termination','control_cycles','raw_path_px','final_x','final_y','turn_counter']:
                assert original[field]==wrapped[field],(spec['layout_id'],field)
    atomic_json(output/'verification.json',dict(checks=checks,elapsed_seconds=time.perf_counter()-start,
        workers=args.workers,training_rerun=False,baseline_wrapper_checks=len(scenarios) if args.quick else 0))
    print('Saved-policy checks passed; no training was performed.')

if __name__=='__main__':main()
