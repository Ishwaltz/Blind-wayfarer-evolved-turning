"""Reconstructed report analysis: Tables 6–8 from saved held-out trial outcomes."""
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLBACKEND','Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from evaluation import paired_summary,bootstrap_means
REF=ROOT/'results/reference'
OUT=ROOT/'results/reproduced'

def read(split,name):return json.loads((REF/'episodes'/split/(name+'.json')).read_text())

def csv_write(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def details(data,base):
    summary,paired=paired_summary(data,base,5000)
    paths=bootstrap_means(paired,'path_change',5000)['95']
    both=[p for p in paired if p['cycle_change'] is not None]
    row=dict(trials=len(data),escapes=sum(r['success'] for r in data),arrivals=sum(r['destination_success'] for r in data),
        other_exits=sum(r['termination']=='boundary_exit' for r in data),timeouts=sum(r['termination']=='iteration_limit' for r in data),
        arrivals_gained=summary['destination_rescues'],arrivals_lost=summary['new_destination_failures'],paired_arrivals=len(both),
        path_saved_m=-summary['mean_path_change']*.05,path_saving_ci_low_m=-paths[1]*.05,path_saving_ci_high_m=-paths[0]*.05,
        cycles_saved=-summary['mean_cycle_change'],cycle_saving_ci_low=-summary['cycle_intervals']['95'][1],cycle_saving_ci_high=-summary['cycle_intervals']['95'][0])
    return row,paired

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    primary=json.loads((REF/'frozen_candidates.json').read_text())['primary']
    base=read('final','fixed30'); names={'Fixed 30°':'fixed30','Learned feedforward policy':primary['learned'],'Extracted depth-three tree':primary['simple']}
    table=[];checks=[];byname={}
    expected={'Learned feedforward policy':(3997,3984,13,3,62,8,3922,1.21,.63,1.76,6.98,-1.69,15.05),
              'Extracted depth-three tree':(3995,3980,15,5,61,11,3919,1.46,.97,1.97,11.55,4.18,19.16)}
    numeric=['escapes','arrivals','other_exits','timeouts','arrivals_gained','arrivals_lost','paired_arrivals','path_saved_m','path_saving_ci_low_m','path_saving_ci_high_m','cycles_saved','cycle_saving_ci_low','cycle_saving_ci_high']
    for label,name in names.items():
        row,paired=details(read('final',name),base);row={'method':label,**row};table.append(row);byname[name]=paired
        if label in expected:
            values=tuple(round(row[k],2) if i>=7 else row[k] for i,k in enumerate(numeric))
            checks.append(dict(item='Table 7: '+label,matched=values==expected[label],computed=values,report=expected[label]))
    csv_write(OUT/'table_7.csv',table)
    families=[]
    for split in ['final','information_confirmation']:
        baseline=read(split,'fixed30');candidate=read(split,primary['simple'])
        for family in sorted({r['family'] for r in baseline}):
            row,_=details([r for r in candidate if r['family']==family],[r for r in baseline if r['family']==family])
            families.append(dict(split=split,family=family,trials=row['trials'],paired_arrivals=row['paired_arrivals'],
                path_change_m=-row['path_saved_m'],cycle_change=-row['cycles_saved'],arrivals_lost=row['arrivals_lost']))
    csv_write(OUT/'table_6_tree.csv',families)
    pairs=byname[primary['simple']];both=[p for p in pairs if p['cycle_change'] is not None]
    baseline_lookup={(r['layout_id'],r['trial']):r for r in base}
    candidate=read('final',primary['simple']);candidate_lookup={(r['layout_id'],r['trial']):r for r in candidate}
    losses=[]
    for p in pairs:
        if p['new_destination_failure']:
            r=candidate_lookup[(p['layout_id'],p['trial'])];b=baseline_lookup[(p['layout_id'],p['trial'])]
            losses.append(dict(layout_id=p['layout_id'],trial=p['trial'],family=p['family'],termination=r['termination'],
                remaining_y_m=r['final_y']*.05,final_x_px=r['final_x'],baseline_cycles=b['control_cycles'],tree_cycles=r['control_cycles'],
                baseline_path_m=b['raw_path_px']*.05,tree_path_m=r['raw_path_px']*.05))
    csv_write(OUT/'lost_arrivals.csv',losses)
    cycles=np.array([p['cycle_change'] for p in both]);paths=np.array([p['path_change']*.05 for p in both])
    arrival_records=[dict(family=p['family'],layout_id=p['layout_id'],change=100*(int(p['policy_destination'])-int(p['baseline_destination']))) for p in pairs]
    narrative=dict(paired_arrivals=len(both),both_improved=int(np.sum((cycles<0)&(paths<0))),median_cycle_change=float(np.median(cycles)),
        faster=int(np.sum(cycles<0)),slower=int(np.sum(cycles>0)),faster_mean_saving=float(-cycles[cycles<0].mean()),slower_mean_added=float(cycles[cycles>0].mean()),
        shorter_but_slower=int(np.sum((paths<0)&(cycles>0))),arrival_change_percentage_points=float(np.mean([p['change'] for p in arrival_records])),
        arrival_change_ci=bootstrap_means(arrival_records,'change',5000)['95'],
        baseline_mean_path_m=float(np.mean([baseline_lookup[(p['layout_id'],p['trial'])]['raw_path_px']*.05 for p in both])),
        tree_mean_path_m=float(np.mean([candidate_lookup[(p['layout_id'],p['trial'])]['raw_path_px']*.05 for p in both])),
        baseline_mean_cycles=float(np.mean([p['baseline_cycles'] for p in both])),tree_mean_cycles=float(np.mean([p['policy_cycles'] for p in both])))
    (OUT/'efficiency_and_reliability.json').write_text(json.dumps(narrative,indent=2))
    checks.append(dict(item='Page 4 paired-arrival counts',matched=(len(both),narrative['both_improved'],narrative['faster'],narrative['slower'],narrative['shorter_but_slower'])==(3919,1553,1578,2203,926)))
    repeat,repeat_pairs=details(read('information_confirmation',primary['simple']),read('information_confirmation','fixed30'))
    (OUT/'independent_repeat.json').write_text(json.dumps(repeat,indent=2))
    checks.append(dict(item='Independent repeat',matched=(repeat['escapes'],repeat['arrivals'],repeat['arrivals_lost'],repeat['paired_arrivals'],round(repeat['path_saved_m'],2),round(repeat['cycles_saved'],2))==(3994,3986,8,3930,1.46,12.32)))
    rule=json.loads((REF/'simple_rule/rule.json').read_text())['tree']
    tests=[(rule['feature'],5),(rule['left']['feature'],7),(rule['left']['left']['threshold'],.3416828066110611),
           (rule['right']['threshold'],.11254973709583282)]
    checks.append(dict(item='Table 8 exact exported tree features and thresholds',matched=all(a==b for a,b in tests)))
    (OUT/'table_8.json').write_text(json.dumps(rule,indent=2))
    others=[]
    for f in sorted((REF/'episodes/final').glob('*.json')):
        data=json.loads(f.read_text());row,_=details(data,base);others.append(dict(controller=f.stem,**row))
    csv_write(OUT/'all_final_controllers.csv',others)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].hist(cycles,bins=60,color='#426a97');axes[0].axvline(0,color='black',lw=1)
    axes[0].set_xlabel('Tree minus fixed 30° control cycles');axes[0].set_ylabel('Paired destination arrivals')
    for split,color in [('final','#2563a5'),('information_confirmation','#d2691e')]:
        rs=[r for r in families if r['split']==split]
        axes[1].plot([r['cycle_change'] for r in rs],range(len(rs)),'o',label='Final test' if split=='final' else 'Independent repeat',color=color)
    axes[1].set_yticks(range(5),[r['family'].replace('_',' ') for r in rs]);axes[1].axvline(0,color='grey',lw=1)
    axes[1].set_xlabel('Mean cycle change on paired arrivals');axes[1].legend();fig.tight_layout()
    fig.savefig(ROOT/'figures/tree_efficiency.png',dpi=180);plt.close(fig)
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2))
    if not all(c['matched'] for c in checks):raise AssertionError('Report mismatch: inspect results/reproduced/verification.json')
    print('Tables 7–8 and paired-arrival counts matched; family, reliability and repeat analyses regenerated.')

if __name__=='__main__':
    main()
    import subprocess
    for script in ['src/narrative_analysis.py','src/earlier_search/reproduce.py','src/plot_diagnostics.py']:
        subprocess.run([sys.executable,str(ROOT/script)],check=True)
