"""Fixed-budget full-journey neuroevolution, rules, information and final tests."""
import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
os.environ['PYTHONNOUSERSITE']='1'

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from engine import CONFIG,ROOT,RESULTS,HORIZON,Constant,layouts,prepare_environment,run_episode,atomic_json,seed_for
from evaluation import (FIELDS,scenario_list,prepare_job,evaluate_population,matrix_baseline,fitness,
                        evaluate_descriptor,descriptor_policy,paired_summary,rowkey)
from policies import (ALL_GROUPS,initial_population,offspring,reduce_genome,encode,
                      DistilledTree,make_policy,tree_definition,names)


def save_npz(path,**kwargs):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npz'); np.savez_compressed(tmp,**kwargs); tmp.replace(path)


def generation_scenarios(seed,generation):
    """Balanced circular batches cover every training layout repeatedly."""
    out=[]
    all_layouts=layouts('training')
    for fi,family in enumerate(CONFIG['families']):
        envs=[s for s in all_layouts if s['family']==family]
        order=np.random.RandomState(seed+fi*97).permutation(len(envs))
        count=min(CONFIG['evolution']['training_layouts_per_generation'][fi],len(envs))
        indices=[order[(generation*count+i)%len(envs)] for i in range(count)]
        out += [(envs[int(i)],t) for i in indices for t in range(CONFIG['splits']['training']['trials'])]
    return out


def collect_teacher(job):
    env,desc,trials=job; records=[]
    for trial in range(trials):
        teacher=descriptor_policy(desc,0)
        def capture(agent,collision):
            records.append({'layout_id':env['layout_id'],'family':env['family'],'trial':trial,
                            'history':[r.copy() for r in agent.history], 'action':None})
        class RecordChoice:
            def choose(self,history):
                action=teacher.choose(history); records[-1]['action']=action; return action
        run_episode(env,trial,RecordChoice(),capture)
    return records


class Pipeline:
    def __init__(self,name,workers,smoke=False):
        self.smoke=smoke; self.name=name; self.workers=workers; self.started=time.time()
        self.directory=RESULTS/name; self.directory.mkdir(parents=True,exist_ok=True)
        self.lock=(self.directory/'process.lock').open('w')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.pool=None; self.baselines={}; self.estimates={}
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in list(ROOT.glob('*.py'))+list((ROOT/'src').rglob('*.py'))+list((ROOT/'configs').glob('*.json'))}
        manifest=self.directory/'manifest.json'
        if manifest.exists():
            old=json.loads(manifest.read_text())
            if old['source_hashes']!=hashes or old['effective_config']!=CONFIG:
                raise RuntimeError('Cannot resume this run with changed code/configuration')
        else:
            atomic_json(manifest,dict(source_hashes=hashes,effective_config=CONFIG,smoke=smoke,
                python=platform.python_version(),packages={p:importlib.metadata.version(p) for p in
                ['numpy','scipy','scikit-learn','Pillow','matplotlib']},
                created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        self.status('setup')

    def status(self,stage,**extra):
        atomic_json(self.directory/'status.json',dict(stage=stage,pid=os.getpid(),workers=self.workers,
            elapsed_process_seconds=time.time()-self.started,
            updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra))
        print(stage,json.dumps(extra),flush=True)

    def prepare(self,split):
        self.status('prepare frozen environments',split=split)
        specs=layouts(split)
        hashes=list(self.pool.map(prepare_job,specs,chunksize=1))
        atomic_json(self.directory/'environment_manifests'/(split+'.json'),
                    [dict(s,geometry_sha256=h) for s,h in zip(specs,hashes)])

    def evaluate(self,desc,split):
        return evaluate_descriptor(self.pool,desc,split,self.directory)

    def baseline(self,split):
        if split not in self.baselines:
            self.baselines[split]=self.evaluate(dict(name='fixed30',kind='constant',angle=30),split)
        return self.baselines[split]

    def verify(self):
        path=self.directory/'baseline_equivalence.json'
        if path.exists(): return
        checks=[]
        fields=['success','destination_success','termination','control_cycles','raw_path_px','final_x','final_y','final_angle','turn_counter']
        for family in CONFIG['families']:
            for env in [s for s in layouts('training') if s['family']==family][:2]:
                for trial in range(2):
                    original=run_episode(env,trial,original=True)
                    wrapped=run_episode(env,trial,Constant(30))
                    if any(original[f]!=wrapped[f] for f in fields): raise AssertionError('Baseline interface mismatch')
                    checks.append(dict(layout_id=env['layout_id'],trial=trial,exact=True))
        atomic_json(path,checks)

    def benchmark(self):
        path=self.directory/'worker_benchmark.json'
        if path.exists():
            chosen=json.loads(path.read_text())['selected_workers']
            if chosen!=self.workers and self.pool is not None:
                self.pool.shutdown(); self.pool=None
            self.workers=chosen; return
        self.pool.shutdown(); self.pool=None
        settings=[min(4,self.workers)] if self.smoke else CONFIG['execution']['worker_candidates']
        spec=dict(kind='recurrent',groups=ALL_GROUPS)
        pop=initial_population(spec,94031,16)
        scenarios=generation_scenarios(94031,0)
        # Include every forest family and both short and long episodes.
        scenario_batch=[]
        for fam in CONFIG['families']:
            scenario_batch += [x for x in scenarios if x[0]['family']==fam][:16]
        results=[]
        for workers in settings:
            started=time.perf_counter()
            with ProcessPoolExecutor(workers) as pool:
                matrix=evaluate_population(pool,pop,spec,scenario_batch)
            elapsed=time.perf_counter()-started
            results.append(dict(workers=workers,episodes=len(pop)*len(scenario_batch),seconds=elapsed,
                                episodes_per_second=len(pop)*len(scenario_batch)/elapsed))
        self.workers=max(results,key=lambda r:r['episodes_per_second'])['workers']
        atomic_json(path,dict(selected_workers=self.workers,results=results))

    def score_descriptor(self,desc,split='selection',family=None):
        rows=self.evaluate(desc,split); baseline=self.baseline(split)
        if family and family!='overall':
            rows=[r for r in rows if r['family']==family]
            baseline=[r for r in baseline if r['family']==family]
        mat=np.asarray([[r[f] for f in FIELDS] for r in rows])
        bm={rowkey(r):r for r in baseline}
        b=np.asarray([[bm[rowkey(r)][f] for f in FIELDS] for r in rows])
        detail=fitness(mat,b)[2][0]
        return detail

    def train_generation(self,track,spec,seed,count,total,generation,warm=None):
        directory=self.directory/'training'/track; directory.mkdir(parents=True,exist_ok=True)
        checkpoint=directory/'checkpoint.npz'; statepath=directory/'state.json'
        state=json.loads(statepath.read_text()) if statepath.exists() else dict(next_generation=0,best=None,curves=[])
        if state['next_generation']>generation: return state
        if state['next_generation']<generation: raise RuntimeError('Missing earlier generation')
        if checkpoint.exists():
            saved=np.load(checkpoint); pop=saved['population']
            if int(saved['next_generation'])!=generation: raise RuntimeError('Checkpoint generation mismatch')
        else: pop=initial_population(spec,seed,count,warm)
        batch=generation_scenarios(seed,generation)
        family=spec.get('objective_family','overall')
        mask=np.asarray([family=='overall' or s['family']==family for s,t in batch])
        bmap={rowkey(r):r for r in self.baseline('training')}
        baseline=matrix_baseline(batch,bmap)
        self.status('full-journey training',track=track,generation=generation+1,total_generations=total,
                    policies=count,paired_scenarios=len(batch))
        began=time.perf_counter()
        matrix=evaluate_population(self.pool,pop,spec,batch)
        strict,explore,details=fitness(matrix[:,mask],baseline[mask])
        report=dict(generation=generation+1,training_details=details,ranking=strict,
                    layout_ids=[s['layout_id'] for s,t in batch],trials=[t for s,t in batch],
                    seconds=time.perf_counter()-began)
        interval=CONFIG['evolution']['selection_interval']
        if generation==0 or (generation+1)%interval==0 or generation+1==total:
            n=CONFIG['evolution']['selection_candidates']
            indices=list(dict.fromkeys(strict[:max(1,n//2)]+explore[:max(1,n//2)]))
            for i in strict:
                if len(indices)>=n: break
                if i not in indices: indices.append(i)
            selected=[]
            for i in indices:
                path=directory/('g%03d_c%02d.npy'%(generation+1,i)); np.save(path,pop[i])
                desc=dict(name=track+'_g%03d_c%02d'%(generation+1,i),kind='genome',file=str(path),spec=spec)
                detail=self.score_descriptor(desc,family=family)
                selected.append(dict(descriptor=desc,detail=detail))
            best=min(selected,key=lambda r:tuple(r['detail']['rank']))
            if state['best'] is None or tuple(best['detail']['rank'])<tuple(state['best']['detail']['rank']): state['best']=best
            report['selection']=selected
            state['curves'].append(dict(generation=generation+1,training_best=details[strict[0]],
                                        selected=best['detail'],best_so_far=state['best']['detail']))
        fraction=generation/max(1,total-1)
        sigma=CONFIG['evolution']['mutation_start']*(1-fraction)+CONFIG['evolution']['mutation_end']*fraction
        nextpop=offspring(pop,spec,strict,explore,seed_for(track,generation,'mutation'),sigma)
        # One durable checkpoint is the resume authority. The state copy is also
        # embedded, so an interruption between atomic writes can be recovered.
        state['next_generation']=generation+1
        save_npz(directory/'generations'/('g%03d.npz'%(generation+1)),population=pop,metrics=matrix)
        atomic_json(directory/'generations'/('g%03d.json'%(generation+1)),report)
        save_npz(checkpoint,population=nextpop,next_generation=generation+1,state_json=json.dumps(state))
        atomic_json(statepath,state)
        return state

    def repair_checkpoint_states(self):
        for checkpoint in (self.directory/'training').glob('*/checkpoint.npz'):
            z=np.load(checkpoint)
            state=json.loads(str(z['state_json']))
            atomic_json(checkpoint.with_name('state.json'),state)

    def train_main(self):
        tracks=[]
        for kind in CONFIG['evolution']['models']:
            for ri,seed in enumerate(CONFIG['evolution']['seeds']):
                tracks.append((kind+'_run%d'%(ri+1),dict(kind=kind,groups=ALL_GROUPS),seed,
                               CONFIG['evolution']['population'],CONFIG['evolution']['generations']))
        for ri,seed in enumerate(CONFIG['evolution']['seeds']):
            tracks.append(('simple_run%d'%(ri+1),dict(kind='tree',groups=ALL_GROUPS,history=2),seed,
                           CONFIG['simple_search']['population'],CONFIG['simple_search']['generations']))
        for generation in range(max(t[4] for t in tracks)):
            for track,spec,seed,count,total in tracks:
                if generation<total: self.train_generation(track,spec,seed,count,total,generation)
        return [json.loads((self.directory/'training'/t[0]/'state.json').read_text())['best']['descriptor'] for t in tracks]

    def distill(self,teacher):
        directory=self.directory/'distillation'; directory.mkdir(exist_ok=True)
        manifest=directory/'candidates.json'
        if manifest.exists(): return json.loads(manifest.read_text())
        events_path=directory/'training_events.pkl'
        self.status('extract simple rules from training journeys',teacher=teacher['name'])
        if events_path.exists():
            with events_path.open('rb') as f: events=pickle.load(f)
        else:
            jobs=[(s,teacher,CONFIG['splits']['training']['trials']) for s in layouts('training')]
            rng=np.random.RandomState(84051); events=[]; seen=0; limit=CONFIG['distillation']['event_limit']
            for batch in self.pool.map(collect_teacher,jobs,chunksize=1):
                for event in batch:
                    seen+=1
                    if len(events)<limit: events.append(event)
                    else:
                        j=rng.randint(seen)
                        if j<limit: events[j]=event
            tmp=events_path.with_suffix('.tmp')
            with tmp.open('wb') as f: pickle.dump(events,f)
            tmp.replace(events_path)
        if not events: raise RuntimeError('No recovery events for extraction')
        candidates=[]
        for length in CONFIG['distillation']['histories']:
            x=np.asarray([encode(e['history'],length) for e in events]); y=np.asarray([e['action'] for e in events])
            # We compare ordinary and balanced fits rather than assuming balanced
            # imitation preserves rare action behaviour. Full journeys decide.
            counts={}
            for e in events: counts[e['layout_id']]=counts.get(e['layout_id'],0)+1
            weights=np.asarray([1/counts[e['layout_id']] for e in events]); weights*=len(weights)/weights.sum()
            for depth in CONFIG['distillation']['depths']:
                for balance in (None,'balanced'):
                    model=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=min(CONFIG['distillation']['minimum_leaf'],max(2,len(events)//20)),
                        random_state=84061,class_weight=balance).fit(x,y,sample_weight=weights)
                    policy=DistilledTree(model,length)
                    name='distilled_h%d_d%d_%s'%(length,depth,balance or 'ordinary')
                    path=directory/(name+'.pkl')
                    with path.open('wb') as f: pickle.dump(policy,f)
                    desc=dict(name=name,kind='distilled',file=str(path),history=length,depth=depth,
                              class_weight=balance,training_agreement=float(np.mean(model.predict(x)==y)),
                              constant30_agreement=float(np.mean(y==30)))
                    desc['selection']=self.score_descriptor(desc)
                    candidates.append(desc)
        atomic_json(manifest,candidates)
        return candidates

    def train_information(self,learned_candidates,simple_candidates,forced=None,suffix=''):
        path=self.directory/('information_search'+suffix+'.json')
        if path.exists(): return json.loads(path.read_text())
        opportunities=[]
        for family in ['overall']+CONFIG['families']:
            simple_better=any(self.score_descriptor(d,family=family)['new_escape']==0 and
                self.score_descriptor(d,family=family)['new_destination']==0 and
                self.score_descriptor(d,family=family)['mean_destination_budgeted_cycle_change']<0 for d in simple_candidates)
            if simple_better: continue
            for desc in learned_candidates:
                score=self.score_descriptor(desc,family=family)
                if score['new_escape']==0 and score['new_destination']==0 and score['mean_destination_budgeted_cycle_change']<0:
                    opportunities.append((family,desc,score))
        if forced:
            opportunities=[(forced['target'],forced['descriptor'],self.score_descriptor(forced['descriptor'],family=forced['target']))]
        if not opportunities:
            out=dict(triggered=False,reason='No selection-set improvement unique to a complex candidate; no claim that information is insufficient.',selected=None)
            atomic_json(path,out); return out
        global_options=[o for o in opportunities if o[0]=='overall']
        family,parent,_=min(global_options or opportunities,key=lambda o:o[2]['mean_destination_budgeted_cycle_change'])
        self.status('minimum-information retraining',target=family,parent=parent['name'])
        groups=list(parent['spec']['groups']); results=[]; selected=None
        for round_number in range(CONFIG['information']['max_rounds']):
            if len(groups)<=1: break
            alternatives=[]
            for remove in groups:
                subset=[g for g in groups if g!=remove]
                spec=dict(kind=parent['spec']['kind'],groups=subset,objective_family=family)
                warm=reduce_genome(np.load(parent['file']),parent['spec'],spec)
                run_candidates=[]
                for ri,seed in enumerate(CONFIG['evolution']['seeds']):
                    track='info%s_r%d_drop_%s_run%d'%(suffix,round_number+1,remove,ri+1)
                    for generation in range(CONFIG['information']['generations']):
                        state=self.train_generation(track,spec,seed,CONFIG['information']['population'],
                            CONFIG['information']['generations'],generation,warm)
                    run_candidates.append(state['best']['descriptor'])
                chosen=min(run_candidates,key=lambda d:tuple(self.score_descriptor(d,family=family)['rank']))
                score=self.score_descriptor(chosen,family=family)
                item=dict(descriptor=chosen,groups=subset,score=score,runs=run_candidates,target=family)
                results.append(item); alternatives.append(item)
                atomic_json(self.directory/('information_progress'+suffix+'.json'),dict(target=family,results=results))
            eligible=[r for r in alternatives if r['score']['new_escape']==0 and r['score']['new_destination']==0 and
                      r['score']['mean_destination_budgeted_cycle_change']<0]
            if not eligible: break
            from engine import GROUPS
            selected=min(eligible,key=lambda r:(sum(len(GROUPS[g]) for g in r['groups']),
                                               r['score']['mean_destination_budgeted_cycle_change']))
            parent=selected['descriptor']; groups=selected['groups']
        out=dict(triggered=True,target=family,results=results,selected=selected,
                 interpretation='Smallest retained subset on this backward-elimination path and finite training budget; not a theoretical minimum. Final testing has not yet occurred.')
        atomic_json(path,out); return out

    def export_rule(self,desc):
        directory=self.directory/'simple_rule'; directory.mkdir(exist_ok=True)
        policy=descriptor_policy(desc,0)
        definition=tree_definition(policy); definition['source']=desc
        atomic_json(directory/'rule.json',definition)
        lines=[]
        def display(node,depth=0):
            if 'angle' in node:
                lines.append('    '*depth+'return %d° clockwise'%node['angle']); return
            lines.append('    '*depth+'if %s <= %.8g:'%(node['name'],node['threshold']))
            display(node['left'],depth+1); lines.append('    '*depth+'else:'); display(node['right'],depth+1)
        display(definition['tree']); (directory/'rule.txt').write_text('\n'.join(lines)+'\n')
        # Standalone Python exports the encoding as well; it does not need sklearn.
        source=(ROOT/'src/standalone_rule_template.py').read_text()
        (directory/'rule.py').write_text(source)

    def final(self,candidates,primary,information):
        frozen=self.directory/'frozen_candidates.json'
        atomic_json(frozen,dict(candidates=candidates,primary=primary,information=information,
                               selected_without_final_outcomes=True))
        self.export_rule(next(d for d in candidates if d['name']==primary['simple']))
        output={}
        for split in ('final','legacy'):
            self.prepare(split); baseline=self.baseline(split)
            output[split]={}
            for index,desc in enumerate(candidates):
                self.status('frozen final evaluation',split=split,controller=desc['name'],
                            controller_number=index+1,total_controllers=len(candidates))
                rows=self.evaluate(desc,split)
                score,paired=paired_summary(rows,baseline,CONFIG['bootstrap_replicates'])
                score['families']={}
                for family in sorted({r['family'] for r in rows}):
                    score['families'][family]=paired_summary([r for r in rows if r['family']==family],
                        [r for r in baseline if r['family']==family],CONFIG['bootstrap_replicates'])[0]
                score['geometry_parameters']={}
                metadata={s['layout_id']:prepare_environment(s) for s in layouts(split)}
                for family,parameters in [('narrow_passages',['gap_px','stagger_px']),('concave_pockets',['mouth_px','depth_px'])]:
                    for parameter in parameters:
                        values=sorted({m['parameters'][parameter] for m in metadata.values() if m['family']==family})
                        for value in values:
                            ids={k for k,m in metadata.items() if m['family']==family and m['parameters'][parameter]==value}
                            sub=[r for r in rows if r['layout_id'] in ids]
                            score['geometry_parameters']['%s:%s=%s'%(family,parameter,value)]=paired_summary(sub,baseline,CONFIG['bootstrap_replicates'])[0]
                output[split][desc['name']]=score
                path=self.directory/'final_comparisons'/split/desc['name']; path.parent.mkdir(parents=True,exist_ok=True)
                atomic_json(path.with_suffix('.json'),score)
                with path.with_suffix('.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(paired[0])); w.writeheader(); w.writerows(paired)
            # Direct paired controls isolate memory and average angle frequency.
            comparisons=[('learned_vs_tuned_fixed',primary['learned'],primary['fixed']),
                         ('learned_vs_random',primary['learned'],primary['random']),
                         ('recurrent_vs_stateless',primary['recurrent'],primary['stateless'])]
            output[split]['direct_controls']={}
            byname={d['name']:d for d in candidates}
            for label,a,b in comparisons:
                arows,brows=self.evaluate(byname[a],split),self.evaluate(byname[b],split)
                result,paired=paired_summary(arows,brows,CONFIG['bootstrap_replicates'])
                result['families']={f:paired_summary([r for r in arows if r['family']==f],brows,
                    CONFIG['bootstrap_replicates'])[0] for f in sorted({r['family'] for r in arows})}
                output[split]['direct_controls'][label]=result
                atomic_json(self.directory/'final_comparisons'/split/(label+'.json'),result)
        # A benefit appearing only in final evaluation must not leave the user's
        # information question unattempted. Any resulting retraining is confirmed
        # on a separate, previously unused set, never on these now-inspected tests.
        if not information['triggered']:
            def promising(score):
                return (score['new_escape_failures']==0 and score['new_destination_failures']==0 and
                        score['mean_budgeted_change']<0 and score['cycle_intervals']['95'][1] is not None and
                        score['cycle_intervals']['95'][1]<0)
            opportunities=[]
            for target in ['overall']+CONFIG['families']:
                def target_score(d):
                    s=output['final'][d['name']]
                    return s if target=='overall' else s['families'][target]
                simple_candidates=[d for d in candidates if d['kind'] in ('constant','distilled') or
                                   d.get('spec',{}).get('kind')=='tree']
                if any(promising(target_score(d)) for d in simple_candidates): continue
                for d in candidates:
                    if d.get('spec',{}).get('kind') not in ('recurrent','stateless'): continue
                    s=target_score(d)
                    if promising(s): opportunities.append(dict(target=target,descriptor=d,effect=s['mean_budgeted_change']))
            if opportunities:
                preferred=[o for o in opportunities if o['target']=='overall'] or opportunities
                forced=min(preferred,key=lambda o:o['effect'])
                information=self.train_information([],[],forced=forced,suffix='_confirmation')
                information['trigger_source']='Previously frozen final results; independent confirmation required'
                confirm_candidates=[forced['descriptor'],next(d for d in candidates if d['name']==primary['simple'])]
                if information.get('selected'): confirm_candidates.append(information['selected']['descriptor'])
                atomic_json(self.directory/'information_confirmation_frozen.json',dict(candidates=confirm_candidates,information=information))
                split='information_confirmation'; self.prepare(split); baseline=self.baseline(split)
                output[split]={}
                for d in confirm_candidates:
                    score,paired=paired_summary(self.evaluate(d,split),baseline,CONFIG['bootstrap_replicates'])
                    score['families']={f:paired_summary([r for r in self.evaluate(d,split) if r['family']==f],
                        baseline,CONFIG['bootstrap_replicates'])[0] for f in CONFIG['families']}
                    output[split][d['name']]=score
                    atomic_json(self.directory/'final_comparisons'/split/(d['name']+'.json'),score)
                information['confirmation_split']=split
        atomic_json(self.directory/'final_summary.json',dict(results=output,primary=primary,information=information))
        self.status('save illustrative journeys and verify replay')
        from diagnostics import save_diagnostics
        save_diagnostics(self.directory,candidates,primary)
        from report import write_report
        write_report(self.directory)
        self.status('complete',report=str(self.directory/'REPORT.md'),final_tests_completed=True)

    def run(self):
        self.repair_checkpoint_states()
        self.pool=ProcessPoolExecutor(self.workers)
        try:
            self.prepare('training'); self.prepare('selection'); self.verify(); self.benchmark()
            if self.pool is None: self.pool=ProcessPoolExecutor(self.workers)
            self.baseline('training'); self.baseline('selection')
            champions=self.train_main()
            learned=[d for d in champions if d['spec']['kind']!='tree']
            teacher=min(learned,key=lambda d:tuple(self.score_descriptor(d)['rank']))
            simple=[d for d in champions if d['spec']['kind']=='tree']+self.distill(teacher)
            selected_simple=min(simple,key=lambda d:tuple(self.score_descriptor(d)['rank']))
            fixed=[dict(name='fixed%d'%a,kind='constant',angle=a) for a in CONFIG['actions']]
            tuned=min(fixed,key=lambda d:tuple(self.score_descriptor(d)['rank']))
            information=self.train_information(learned,simple+fixed)
            teacher_rows=self.evaluate(teacher,'selection')
            counts=np.asarray([sum(r['angle_counts'].get(str(a),0) for r in teacher_rows) for a in CONFIG['actions']],float)
            if counts.sum()==0: counts[4]=1
            random=dict(name='frequency_matched_random',kind='random',probabilities=(counts/counts.sum()).tolist())
            recurrent=min([d for d in learned if d['spec']['kind']=='recurrent'],key=lambda d:tuple(self.score_descriptor(d)['rank']))
            stateless=min([d for d in learned if d['spec']['kind']=='stateless'],key=lambda d:tuple(self.score_descriptor(d)['rank']))
            candidates=champions+[selected_simple]+fixed+[random]
            if information.get('selected'): candidates.append(information['selected']['descriptor'])
            candidates=list({d['name']:d for d in candidates}.values())
            primary=dict(learned=teacher['name'],simple=selected_simple['name'],fixed=tuned['name'],
                         random=random['name'],recurrent=recurrent['name'],stateless=stateless['name'])
            self.final(candidates,primary,information)
        finally:
            if self.pool is not None: self.pool.shutdown()


def smoke_config():
    for split,s in CONFIG['splits'].items():
        if split=='legacy': s['counts']=[2,0,0,0,0]
        else: s['counts']=[4,1,1,1,1]; s['seed_offset']+=10000000
        s['trials']=2
    CONFIG['evolution'].update(seeds=[94103],population=12,generations=2,selection_interval=1,
                              selection_candidates=2,training_layouts_per_generation=[4,1,1,1,1])
    CONFIG['simple_search'].update(population=12,generations=2)
    CONFIG['information'].update(population=12,generations=2,max_rounds=1)
    CONFIG['distillation'].update(histories=[1,2],depths=[1,2],minimum_leaf=2,event_limit=2000)
    CONFIG['bootstrap_replicates']=100


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run-name',default='full'); parser.add_argument('--workers',type=int,default=20)
    parser.add_argument('--smoke',action='store_true'); args=parser.parse_args()
    if args.smoke: smoke_config()
    p=Pipeline(args.run_name,args.workers,args.smoke)
    try: p.run()
    except BaseException as exc:
        p.status('failed',error=repr(exc)); (p.directory/'error.txt').write_text(traceback.format_exc()); raise

if __name__=='__main__': main()
