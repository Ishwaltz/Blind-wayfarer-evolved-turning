"""Post-test descriptive examples, never used to tune a controller."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from PIL import Image

from engine import layouts,environment_directory,prepare_environment,run_episode,atomic_json
from evaluation import descriptor_policy,rowkey


def replay(spec,trial,desc,expected):
    agent_ref=[]; decisions=[]; policy=descriptor_policy(desc,0)
    def capture(agent,collision):
        if not agent_ref: agent_ref.append(agent)
    class LoggingSelector:
        def choose(self,history):
            angle=policy.choose(history)
            sim=agent_ref[0].sim
            # Ground-truth positions are logged only after action computation.
            decisions.append(dict(cycle=sim._cycle,history=[r.copy() for r in history],angle=angle,
                                  x=sim.robot_x,y=sim.robot_y))
            return angle
    row=run_episode(spec,trial,LoggingSelector(),capture)
    for field in ['success','destination_success','control_cycles','raw_path_px','final_x','final_y']:
        if row[field]!=expected[field]: raise AssertionError('Saved trajectory replay mismatch: '+field)
    trajectory=agent_ref[0].sim.trajectory if agent_ref else []
    return dict(outcome=row,decisions=decisions,trajectory=trajectory)


def save_diagnostics(directory,candidates,primary):
    directory=Path(directory); out=directory/'behaviour'; out.mkdir(exist_ok=True)
    done=out/'manifest.json'
    if done.exists(): return
    descs={d['name']:d for d in candidates}
    base_rows=json.loads((directory/'episodes/final/fixed30.json').read_text())
    base={rowkey(r):r for r in base_rows}; specs={s['layout_id']:s for s in layouts('final')}
    frequency=[]; examples=[]
    for tag,name in [('learned',primary['learned']),('simple',primary['simple'])]:
        data=json.loads((directory/'episodes/final'/(name+'.json')).read_text())
        for family in sorted({r['family'] for r in data}):
            selected=[r for r in data if r['family']==family]
            angles={a:sum(r['angle_counts'].get(str(a),0) for r in selected) for a in range(10,51,5)}
            frequency.extend(dict(controller=name,family=family,angle=a,count=n) for a,n in angles.items())
            bylayout={}
            for r in selected:
                b=base[rowkey(r)]
                if r['destination_success'] and b['destination_success']:
                    bylayout.setdefault(r['layout_id'],[]).append(r)
            means={k:np.mean([r['control_cycles']-base[rowkey(r)]['control_cycles'] for r in rs]) for k,rs in bylayout.items()}
            for sign,label in [(-1,'faster'),(1,'slower')]:
                choices=sorted([k for k,v in means.items() if sign*v>0],key=lambda k:means[k])
                if not choices: continue
                layout=choices[len(choices)//2]
                row=min(bylayout[layout],key=lambda r:abs(r['control_cycles']-base[rowkey(r)]['control_cycles']-means[layout]))
                identity=tag+'_'+family+'_'+label
                baseline=replay(specs[layout],row['trial'],descs['fixed30'],base[rowkey(row)])
                adapted=replay(specs[layout],row['trial'],descs[name],row)
                atomic_json(out/(identity+'.json'),dict(selection='Median layout effect among jointly successful cases of this sign; trial closest to its layout mean.',
                    baseline=baseline,adapted=adapted,layout_id=layout,trial=row['trial']))
                meta=prepare_environment(specs[layout]); fig,ax=plt.subplots(figsize=(6,6))
                ax.imshow(Image.open(environment_directory(specs[layout])/'map.png'))
                for centre,radius,_ in meta['trees']: ax.add_patch(Circle(centre,radius,color='#228b22'))
                for result,color,label2 in [(baseline,'#334155','Original 30°'),(adapted,'#c2410c',tag.capitalize())]:
                    xy=np.asarray(result['trajectory'])
                    if len(xy): ax.plot(xy[:,0],xy[:,1],color=color,lw=1.2,label=label2)
                ax.set_xlim(0,1000); ax.set_ylim(1000,0); ax.set_aspect('equal')
                ax.set_title('%s: %s example\n%d → %d cycles'%(family,label,baseline['outcome']['control_cycles'],row['control_cycles']),fontsize=11)
                ax.legend(fontsize=9); ax.set_xlabel('Simulator pixels'); ax.set_ylabel('Simulator pixels')
                fig.tight_layout(); fig.savefig(out/(identity+'.png'),dpi=140); plt.close(fig)
                examples.append(dict(file=identity,controller=name,layout_id=layout,trial=row['trial'],
                                     cycle_change=row['control_cycles']-base[rowkey(row)]['control_cycles']))
    with (out/'angle_frequencies.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(frequency[0])); w.writeheader(); w.writerows(frequency)
    atomic_json(done,dict(examples=examples,interpretation='Descriptive illustrations, selected after testing; not independent evidence of a causal mechanism. Replays match saved outcomes exactly.'))
