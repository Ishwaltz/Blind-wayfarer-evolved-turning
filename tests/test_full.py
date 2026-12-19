import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from engine import (Constant,FrozenSimulation,SensorAgent,run_episode,layouts,CONFIG)
from policies import (ALL_GROUPS,Neural,EvolvedTree,DistilledTree,initial_population,
                      fixed_genome,encode,encoded_record,reduce_genome,tree_definition)
from evaluation import fitness,paired_summary
from run_full import generation_scenarios


def test_spec(family='concave_pockets'):
    s=dict(next(s for s in layouts('training') if s['family']==family))
    s['geometry_seed']+=40000000; s['layout_id']='unit_'+s['layout_id']
    return s
test_spec.__test__=False


def test_original_and_wrapped_baseline_exact_full_journeys():
    for family in CONFIG['families']:
        s=test_spec(family)
        a=run_episode(s,0,original=True); b=run_episode(s,0,Constant(30))
        for field in ['success','destination_success','termination','control_cycles','raw_path_px','final_x','final_y','turn_counter']:
            assert a[field]==b[field]


def test_geometry_fixed_and_noise_independent():
    a=FrozenSimulation(test_spec(),31); b=FrozenSimulation(test_spec(),32)
    assert a.random_obstacles==b.random_obstacles
    assert np.array_equal(a.wall_lookup,b.wall_lookup)
    assert not np.array_equal(a._draws,b._draws)
    c=FrozenSimulation(test_spec(),31)
    assert a._draws is c._draws
    assert not a._draws.flags.writeable


def test_command_count_does_not_read_successful_movement():
    sim=FrozenSimulation(test_spec(),31); agent=SensorAgent(sim,Constant())
    sim.collision_check=lambda:['None',0]
    def stuck_command(): sim.forward_commands_this_cycle+=1
    sim.move_forward=stuck_command
    sim.begin_cycle(0); before=sim.path_length; agent.step()
    assert sim.path_length==before and agent.forward_cycles==1


def test_encoding_counter_is_not_wrapped_or_clipped():
    records=[[0,0,10,12,1,30,v,1] for v in [0,360,720,1440]]
    vals=[encoded_record(r)[8] for r in records]
    assert all(a<b for a,b in zip(vals,vals[1:]))
    assert encoded_record([0,0,50,50,1,30,0,0])[4]>.8


def test_removed_inputs_cannot_change_reduced_policy():
    spec={'kind':'recurrent','groups':['progress']}
    genome=initial_population(spec,551,12)[-1]
    h1=[[10,20,3,9,1,15,720,1]]; h2=[[170,-90,3,9,0,50,-720,0]]
    assert np.array_equal(encode(h1,1,['progress']),encode(h2,1,['progress']))
    a,b=Neural(genome,spec),Neural(genome,spec)
    for i in range(8):
        assert a.choose(h1)==b.choose(h2)
        assert np.array_equal(a.hidden,b.hidden)


def test_constant_policies_and_reset_memory():
    for kind in ['recurrent','stateless','tree']:
        spec={'kind':kind,'groups':ALL_GROUPS,'history':2}
        for angle in CONFIG['actions']:
            cls=EvolvedTree if kind=='tree' else Neural
            p=cls(fixed_genome(spec,angle),spec)
            for i in range(3): assert p.choose([[90,30,1,6,1,20,720,0]])==angle
    spec={'kind':'recurrent','groups':ALL_GROUPS}
    genome=initial_population(spec,551,12)[-1]
    a,b=Neural(genome,spec),Neural(genome,spec)
    h=[[90,30,1,6,1,20,720,0]]
    assert a.choose(h)==b.choose(h)
    assert np.array_equal(a.hidden,b.hidden)


def test_reduced_warm_start_preserves_remaining_weights():
    source={'kind':'recurrent','groups':ALL_GROUPS}
    target={'kind':'recurrent','groups':['progress','turn_counter']}
    g=initial_population(source,662,12)[-1]
    small=reduce_genome(g,source,target)
    p=Neural(small,target)
    assert p.w_in.shape[1]==3 and np.isfinite(small).all()


def test_failure_never_beats_success_in_selection():
    baseline=np.array([[1,1,100,100,1,0],[1,1,100,100,1,0]],float)
    unsafe=np.array([[1,0,1,1,1,1],[1,1,1,1,1,1]],float)
    safe=np.array([[1,1,99,99,1,1],[1,1,99,99,1,1]],float)
    ranking,_,detail=fitness(np.stack([unsafe,safe]),baseline)
    assert ranking[0]==1
    assert detail[0]['mean_destination_budgeted_cycle_change']>0


def test_circular_batches_cover_all_training_layouts_without_repeats():
    seen=set()
    for g in range(16):
        batch=generation_scenarios(74103,g)
        assert len(batch)==256
        assert len({(s['layout_id'],t) for s,t in batch})==256
        seen.update(s['layout_id'] for s,t in batch)
    assert seen=={s['layout_id'] for s in layouts('training')}
    sets=[{s['geometry_seed'] for s in layouts(split)} for split in ['training','selection','final']]
    assert all(not a.intersection(b) for i,a in enumerate(sets) for b in sets[i+1:])


def test_interval_counts_layouts_and_destination_misses():
    base=[]; candidate=[]
    for i in range(10):
        for t in range(4):
            b=dict(layout_id=str(i),family='x',trial=t,success=True,destination_success=True,
                   control_cycles=100,raw_path_px=100)
            base.append(b); candidate.append(dict(b,control_cycles=90,raw_path_px=90))
    s,_=paired_summary(candidate,base,200)
    assert s['layouts']==10 and s['trials']==40 and s['primary_evidence']
    candidate[0]['destination_success']=False
    s,_=paired_summary(candidate,base,200)
    assert s['new_escape_failures']==0 and s['new_destination_failures']==1 and not s['primary_evidence']


def test_standalone_rule_matches_tree_actions(tmp_path):
    rng=np.random.RandomState(4)
    histories=[]
    for _ in range(100):
        histories.append([[float(rng.uniform(-180,180)),float(rng.uniform(-180,180)),int(rng.randint(0,100)),
                           int(rng.randint(0,200)),int(rng.randint(2)),int(rng.choice(CONFIG['actions'])),
                           float(rng.uniform(-900,900)),int(rng.randint(2))] for _ in range(2)])
    spec={'kind':'tree','groups':ALL_GROUPS,'history':2}
    evolved=EvolvedTree(initial_population(spec,4,12)[-1],spec)
    x=np.array([encode(h,2) for h in histories]); y=np.where(x[:,4]>.6,20,30)
    model=DecisionTreeClassifier(max_depth=3).fit(x,y)
    distilled=DistilledTree(model,2)
    for index,policy in enumerate([evolved,distilled]):
        (tmp_path/'rule.json').write_text(json.dumps(tree_definition(policy)))
        source=Path(__file__).resolve().parents[1]/'src/standalone_rule_template.py'
        dest=tmp_path/'rule.py'; dest.write_text(source.read_text())
        module_spec=importlib.util.spec_from_file_location('standalone%d'%index,dest)
        module=importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
        assert all(module.choose_angle(h)==policy.choose(h) for h in histories)
