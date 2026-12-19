"""Paired full-journey evaluation, with no future access by policies."""
import copy
import json
import pickle
import time
from pathlib import Path

import numpy as np
from scipy.stats import beta

from engine import (CONFIG, HORIZON, Constant, run_episode, layouts, seed_for,
                    prepare_environment, atomic_json)
from policies import make_policy, RandomPolicy

FIELDS = ['success','destination_success','control_cycles','raw_path_px','recovery_pivots','non30_pivots']


def rowkey(r): return (r['layout_id'],int(r['trial']))


def scenario_list(split):
    return [(s,t) for s in layouts(split) for t in range(CONFIG['splits'][split]['trials'])]


def prepare_job(spec):
    return prepare_environment(spec)['geometry_sha256']


def population_job(job):
    spec,trials,policy_spec,genomes,start=job
    array=np.zeros((len(genomes),len(trials),len(FIELDS)),dtype=np.float64)
    for i,g in enumerate(genomes):
        for j,t in enumerate(trials):
            r=run_episode(spec,t,make_policy(g,policy_spec))
            array[i,j]=[r[f] for f in FIELDS]
    return spec['layout_id'],start,array


def evaluate_population(pool,pop,spec,scenarios):
    grouped={}
    for env,trial in scenarios:
        grouped.setdefault(env['layout_id'],[env,[]])[1].append(trial)
    index={ (env['layout_id'],trial):i for i,(env,trial) in enumerate(scenarios)}
    jobs=[]; chunk=CONFIG['execution']['population_chunk']
    for env,trials in grouped.values():
        for start in range(0,len(pop),chunk):
            jobs.append((env,trials,spec,pop[start:start+chunk],start))
    out=np.zeros((len(pop),len(scenarios),len(FIELDS)))
    for layout,start,arr in pool.map(population_job,jobs,chunksize=1):
        trials=grouped[layout][1]
        for j,t in enumerate(trials): out[start:start+len(arr),index[(layout,t)]]=arr[:,j]
    return out


def matrix_baseline(scenarios,baseline):
    return np.asarray([[baseline[(s['layout_id'],t)][f] for f in FIELDS] for s,t in scenarios],float)


def fitness(matrix,baseline):
    """Lexicographic reliability; scalar exploration uses failures at horizon."""
    if matrix.ndim==2: matrix=matrix[None,:,:]
    records=[]
    for m in matrix:
        new_escape=int(np.sum((baseline[:,0]>0)&(m[:,0]==0)))
        new_dest=int(np.sum((baseline[:,1]>0)&(m[:,1]==0)))
        cost=np.where(m[:,1]>0,m[:,2],HORIZON)
        base_cost=np.where(baseline[:,1]>0,baseline[:,2],HORIZON)
        delta=float(np.mean(cost-base_cost))
        strict=(new_escape,new_dest,int(np.sum(m[:,1]==0)),delta)
        records.append(dict(rank=list(strict),new_escape=new_escape,new_destination=new_dest,
                            destination_failures=int(np.sum(m[:,1]==0)),
                            mean_destination_budgeted_cycle_change=delta,
                            mean_path_change=float(np.mean(m[:,3]-baseline[:,3])),
                            non30_fraction=float(np.sum(m[:,5])/max(1,np.sum(m[:,4]))),
                            exploration_score=delta+HORIZON*(new_escape+new_dest)/len(baseline)))
    strict=sorted(range(len(records)),key=lambda i:tuple(records[i]['rank']))
    explore=sorted(range(len(records)),key=lambda i:records[i]['exploration_score'])
    return strict,explore,records


_LOADED={}
def descriptor_policy(desc,seed):
    kind=desc['kind']
    if kind=='constant': return Constant(desc['angle'])
    if kind=='random': return RandomPolicy(desc['probabilities'],seed)
    path=Path(desc['file'])
    if not path.is_absolute(): path=Path(__file__).resolve().parents[1]/path
    path=str(path)
    if path not in _LOADED:
        if kind=='distilled':
            with open(path,'rb') as f: _LOADED[path]=pickle.load(f)
        else: _LOADED[path]=np.load(path)
    if kind=='distilled': return copy.deepcopy(_LOADED[path])
    return make_policy(_LOADED[path],desc['spec'])


def descriptor_job(job):
    env,trials,desc=job
    rows=[]
    for t in trials:
        policy=descriptor_policy(desc,seed_for('random-policy',desc['name'],env['layout_id'],t))
        rows.append(run_episode(env,t,policy))
    return rows


def evaluate_descriptor(pool,desc,split,directory):
    path=Path(directory)/'episodes'/split/(desc['name']+'.json')
    if path.exists(): return json.loads(path.read_text())
    trials=list(range(CONFIG['splits'][split]['trials']))
    rows=[r for group in pool.map(descriptor_job,[(s,trials,desc) for s in layouts(split)],chunksize=1) for r in group]
    atomic_json(path,rows)
    return rows


def bootstrap_means(rows,field,reps=5000):
    """Resample independent layouts within each fixed forest-family stratum."""
    groups={}
    for r in rows:
        groups.setdefault(r['family'],{}).setdefault(r['layout_id'],[]).append(r[field])
    rng=np.random.RandomState(84021)
    sums=np.zeros(reps); counts=np.zeros(reps)
    for family,layouts_ in sorted(groups.items()):
        values=np.asarray([[sum(v for v in vs if v is not None),sum(v is not None for v in vs)]
                           for _,vs in sorted(layouts_.items())],float)
        if not len(values): continue
        indices=rng.randint(0,len(values),(reps,len(values)))
        draw=values[indices].sum(axis=1)
        sums+=draw[:,0]; counts+=draw[:,1]
    if not np.any(counts): return {'95':[None,None],'97.5':[None,None]}
    estimates=sums[counts>0]/counts[counts>0]
    return {'95':np.quantile(estimates,[.025,.975]).tolist(),
            '97.5':np.quantile(estimates,[.0125,.9875]).tolist()}


def paired_summary(data,baseline,reps=5000):
    bmap={rowkey(r):r for r in baseline}; paired=[]
    for r in data:
        b=bmap[rowkey(r)]; both=r['destination_success'] and b['destination_success']
        paired.append(dict(layout_id=r['layout_id'],family=r['family'],trial=r['trial'],
            baseline_escape=b['success'],policy_escape=r['success'],
            baseline_destination=b['destination_success'],policy_destination=r['destination_success'],
            new_escape_failure=b['success'] and not r['success'],
            new_destination_failure=b['destination_success'] and not r['destination_success'],
            destination_rescue=not b['destination_success'] and r['destination_success'],
            baseline_cycles=b['control_cycles'],policy_cycles=r['control_cycles'],
            cycle_change=r['control_cycles']-b['control_cycles'] if both else None,
            path_change=r['raw_path_px']-b['raw_path_px'] if both else None,
            budgeted_change=(r['control_cycles'] if r['destination_success'] else HORIZON)-
                            (b['control_cycles'] if b['destination_success'] else HORIZON)))
    new_escape=sum(p['new_escape_failure'] for p in paired)
    new_dest=sum(p['new_destination_failure'] for p in paired)
    joined=[p for p in paired if p['cycle_change'] is not None]
    cis=bootstrap_means(paired,'cycle_change',reps)
    budget_ci=bootstrap_means(paired,'budgeted_change',reps)
    n=len({p['layout_id'] for p in paired})
    k=len({p['layout_id'] for p in paired if p['new_escape_failure'] or p['new_destination_failure']})
    s=dict(trials=len(paired),layouts=n,baseline_escape=sum(p['baseline_escape'] for p in paired),
           policy_escape=sum(p['policy_escape'] for p in paired),
           baseline_destination=sum(p['baseline_destination'] for p in paired),
           policy_destination=sum(p['policy_destination'] for p in paired),
           new_escape_failures=new_escape,new_destination_failures=new_dest,
           destination_rescues=sum(p['destination_rescue'] for p in paired),
           mean_cycle_change=float(np.mean([p['cycle_change'] for p in joined])) if joined else None,
           mean_path_change=float(np.mean([p['path_change'] for p in joined])) if joined else None,
           mean_budgeted_change=float(np.mean([p['budgeted_change'] for p in paired])),
           cycle_intervals=cis,budgeted_intervals=budget_ci,
           upper95_layout_new_failure_risk=float(beta.ppf(.95,k+1,n-k)) if k<n else 1,
           faster=sum(p['cycle_change'] is not None and p['cycle_change']<0 for p in paired),
           slower=sum(p['cycle_change'] is not None and p['cycle_change']>0 for p in paired))
    s['candidate_improvement']=bool(new_escape==0 and new_dest==0 and s['mean_budgeted_change']<0)
    s['primary_evidence']=bool(s['candidate_improvement'] and cis['97.5'][1] is not None and cis['97.5'][1]<0
                               and budget_ci['97.5'][1]<0)
    return s,paired
