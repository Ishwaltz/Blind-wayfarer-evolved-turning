"""Reconstruct the report's additional comparisons from saved trial records."""
import csv,gzip,json,math
from collections import Counter
from pathlib import Path
import numpy as np
from engine import ROOT
from evaluation import paired_summary, descriptor_policy
REF=ROOT/'results/reference';OUT=ROOT/'results/reproduced'
def read(split,name):return json.loads((REF/'episodes'/split/(name+'.json')).read_text())
def main():
 frozen=json.loads((REF/'frozen_candidates.json').read_text());primary=frozen['primary'];base=read('final','fixed30');checks=[];out={}
 memory,_=paired_summary(read('final',primary['recurrent']),read('final',primary['learned']))
 random=next(d for d in frozen['candidates'] if d['kind']=='random');random_summary,_=paired_summary(read('final',random['name']),base)
 out['recurrent_minus_feedforward']=memory;out['matched_frequency_random']=random_summary
 checks.append(dict(item='Memory comparison and matched-frequency random turns',matched=round(memory['mean_cycle_change'],2)==3.55 and [round(x,2) for x in memory['cycle_intervals']['95']]==[-3.73,10.47] and round(random_summary['mean_cycle_change'],2)==26.01))
 learned=[d for d in frozen['candidates'] if d['kind'] not in ['constant','random']]
 comparisons={d['name']:paired_summary(read('final',d['name']),base)[0] for d in learned};out['learned_reliability']=comparisons
 trees=[s for n,s in comparisons.items() if n.startswith('simple_') and s['new_escape_failures']==0]
 checks.append(dict(item='Ten candidates lose arrivals; two direct trees retain escapes',matched=len(comparisons)==10 and all(s['new_destination_failures']>0 for s in comparisons.values()) and sorted(s['new_destination_failures'] for s in trees)==[3,8]))
 repeat=json.loads((REF/'information_confirmation_frozen.json').read_text());desc=next(d for d in repeat['candidates'] if d.get('spec',{}).get('groups')==['previous_action'])
 data=read('information_confirmation',desc['name']);baseline=read('information_confirmation','fixed30')
 overall,_=paired_summary(data,baseline);pockets,_=paired_summary([r for r in data if r['family']=='concave_pockets'],[r for r in baseline if r['family']=='concave_pockets'])
 policy=descriptor_policy(desc,0);history=[];sequence=[];previous=30
 for i in range(100):
  history.append([0,0,0,1,1,previous,0,1]);previous=policy.choose(history[-8:]);sequence.append(previous)
 out['previous_command_only']=dict(overall=overall,pockets=pockets,first_100_angles=sequence)
 checks.append(dict(item='Previous-command-only repeat performance',matched=round(overall['mean_path_change']*.05,2)==.63 and round(overall['mean_cycle_change'],1)==10.5 and round(pockets['mean_path_change']*.05,2)==-1.94 and round(pockets['mean_cycle_change'],1)==-30.7))
 checks.append(dict(item='Previous-command-only alternation after nine pivots',matched=set(sequence[9:])=={20,25} and all(a!=b for a,b in zip(sequence[9:-1],sequence[10:]))))
 counts=Counter()
 with gzip.open(REF/'turn_audit/decisions.csv.gz','rt') as stream:
  for r in csv.DictReader(stream):
   first=int(r['first']);angle=int(r['angle']);counts['first' if first else 'repeat']+=1;counts['first_below30']+=int(first and angle<30);counts['repeat_above30']+=int(not first and angle>30)
 out['turn_counts']=dict(counts);checks.append(dict(item='First and repeat turn counts',matched=dict(counts)==dict(first=66111,repeat=43418,first_below30=62302,repeat_above30=43418)))
 rule=json.loads((REF/'simple_rule/rule.json').read_text())['tree']
 # Check all branches, including feature identities and exact thresholds.
 def simplify(n):return n.get('angle') if 'angle' in n else [n['feature'],n['threshold'],simplify(n['left']),simplify(n['right'])]
 expected=[5,.19411838799715042,[7,.25,[1,.3416828066110611,40,45],35],[2,.11254973709583282,[4,.9094396531581879,10,30],[6,.5,15,20]]]
 checks.append(dict(item='Every Table 8 branch and leaf',matched=simplify(rule)==expected and math.log1p(1)/math.log(101)<=expected[1]<math.log1p(2)/math.log(101) and math.log1p(65)/math.log(101)<=expected[3][2][1]<math.log1p(66)/math.log(101)))
 (OUT/'additional_comparisons.json').write_text(json.dumps(out,indent=2));(OUT/'additional_verification.json').write_text(json.dumps(checks,indent=2));assert all(c['matched'] for c in checks),checks
 print('Memory, reduced observations, reliability, turn counts and every tree branch verified.')
if __name__=='__main__':main()
