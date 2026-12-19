"""Produce reports from frozen evaluation results, including negative results."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def write_report(directory):
    directory=Path(directory)
    data=json.loads((directory/'final_summary.json').read_text()); primary=data['primary']
    lines=['# Full adaptive-turning experiment — results','',
           'Complete-journey evolutionary training, followed by frozen final evaluation. '
           'Control cycles are a simulator time measure, not calibrated physical seconds.','',
           '## Primary results','',
           '| Test set | Candidate | Escapes | Destinations | New escape / destination failures | Mean cycle change [95% interval] | Primary evidence |',
           '|---|---|---:|---:|---:|---|---|']
    table=[]
    for split,results in data['results'].items():
        for name,s in results.items():
            if name=='direct_controls': continue
            table.append(dict(split=split,controller=name,trials=s['trials'],layouts=s['layouts'],
                escapes=s['policy_escape'],destinations=s['policy_destination'],
                baseline_escapes=s['baseline_escape'],baseline_destinations=s['baseline_destination'],
                new_escape_failures=s['new_escape_failures'],new_destination_failures=s['new_destination_failures'],
                mean_cycle_change=s['mean_cycle_change'],cycle_ci_low=s['cycle_intervals']['95'][0],
                cycle_ci_high=s['cycle_intervals']['95'][1],mean_path_change_px=s['mean_path_change'],
                mean_destination_budgeted_cycle_change=s['mean_budgeted_change']))
            if name in (primary['learned'],primary['simple']):
                ci=s['cycle_intervals']['95']
                effect='unavailable' if s['mean_cycle_change'] is None else '%+.2f [%+.2f, %+.2f]'%(s['mean_cycle_change'],*ci)
                label='Learned policy' if name==primary['learned'] else 'Simple rule'
                lines.append('| %s | %s | %d/%d | %d/%d | %d / %d | %s | %s |'%(
                    split,label,s['policy_escape'],s['trials'],s['policy_destination'],s['trials'],
                    s['new_escape_failures'],s['new_destination_failures'],effect,'Yes' if s['primary_evidence'] else 'No'))
    with (directory/'overall_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    lines += ['', 'Primary evidence requires zero observed new escape and destination failures, '
              'plus a negative upper 97.5% interval for both jointly successful cycle differences '
              'and destination-budgeted costs. The 97.5% intervals cover the two prespecified time claims. '
              'This is not a guarantee of zero risk on other forests.', '',
              '## Forest configurations', '',
              '| Family | Learned cycle change [95% interval] | Simple-rule cycle change [95% interval] |',
              '|---|---|---|']
    fresh=data['results']['final']
    for family in fresh[primary['learned']]['families']:
        cells=[]
        for name in (primary['learned'],primary['simple']):
            s=fresh[name]['families'][family]
            cells.append('unavailable' if s['mean_cycle_change'] is None else '%+.2f [%+.2f, %+.2f]'%(
                s['mean_cycle_change'],*s['cycle_intervals']['95']))
        lines.append('| %s | %s | %s |'%(family,*cells))
    lines += ['', 'Family and geometry-parameter analyses are exploratory. Detailed failure counts '
              'and paired records are in final_comparisons/. A mean saving in one family does not '
              'establish that the robot recognizes that configuration; compare learned_vs_random '
              'and learned_vs_tuned_fixed. The robot receives no family or geometry label.', '',
              '## Learning, memory and rule extraction', '',
              'Each of three recurrent and three stateless searches received the full 64-policy, '
              '150-generation budget. Three direct small-tree searches received 32 policies and '
              '100 generations. Smoke runs use their separately recorded reduced configuration. '
              'Selection-set curves are not final-test results.', '',
              'The no-memory comparator still receives the current record, including the previous '
              'command and elapsed-cycle summaries. The recurrent comparison tests additional '
              'carried internal state. All independent-run champions are reported, including '
              'constant or unsuccessful outcomes.', '',
              'The selected executable simple rule is in simple_rule/rule.py, with rule.json '
              'and a readable rule.txt. It qualifies as an improved rule only if final performance '
              'supports that conclusion. Action imitation agreement alone is insufficient.', '',
              '## Information requirement', '']
    info=data['information']
    if not info['triggered']:
        lines += [info['reason'], 'The minimum useful information remains unidentified.']
    elif not info.get('selected'):
        lines += ['Reduced-input retraining ran, but no smaller set retained the selection-set benefit. '
                  'This is not a proof that every input is necessary.']
    else:
        chosen=info['selected']; name=chosen['descriptor']['name']; target=info['target']
        evaluation=data['results'][info.get('confirmation_split','final')]
        score=evaluation[name] if target=='overall' else evaluation[name]['families'][target]
        retained=score['new_escape_failures']==0 and score['new_destination_failures']==0 and (
            score['cycle_intervals']['95'][1] is not None and score['cycle_intervals']['95'][1]<0)
        lines += ['Selection chose groups **%s**, targeting **%s**. Independent final support: **%s**.'%(
            ', '.join(chosen['groups']),target,'yes' if retained else 'not established'),
            'This is the smallest subset retained along the tested backward-elimination path, '
            'not an exhaustive minimum across all policies and input combinations. Reduced '
            'searches had a smaller stated budget; failures do not establish necessity. The '
            'underlying Forest-Pledge controller retains its original sensing.']
    lines += ['', '## Scope', '',
              'New-test forests were not used for fitting, selection or rule extraction. The '
              'legacy set reuses saved local trial-0 geometry with new matched noise; it is '
              'historical evidence, not a fresh holdout or verified reproduction of authors’ '
              'published seeds. All geometry is frozen across noise trials.', '',
              'The simulator’s motion, collision, compass and turning-time limitations remain. '
              'Successful rotations change the original turn counter by their chosen magnitude. '
              'No unverified variable-angle escape guarantee is asserted.', '',
              'The behaviour/ directory contains exact trajectory replays, decision records '
              'and angle frequencies by family. Faster/slower examples use the median layout '
              'effect within each sign, not the largest wins. These examples are descriptive.', '',
              '![Selection learning curves](learning_curves.png)', '',
              'Sources: manifest.json, training/*/generations/, frozen_candidates.json, '
              'final_summary.json, overall_results.csv and final_comparisons/.']
    (directory/'REPORT.md').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    for path in sorted((directory/'training').glob('*/state.json')):
        if path.parent.name.startswith('info_'): continue
        state=json.loads(path.read_text()); curve=state['curves']
        axes[0].plot([p['generation'] for p in curve],
                     [p['best_so_far']['mean_destination_budgeted_cycle_change'] for p in curve],label=path.parent.name)
        axes[1].plot([p['generation'] for p in curve],[p['best_so_far']['new_destination'] for p in curve])
    axes[0].axhline(0,color='black',lw=.7); axes[0].set_ylabel('Selection cost change (cycles)')
    axes[1].set_ylabel('New destination failures'); axes[1].set_xlabel('Generation')
    axes[0].legend(fontsize=8,ncol=3); fig.suptitle('Learning curves — best candidate on selection data')
    fig.tight_layout(); fig.savefig(directory/'learning_curves.png',dpi=160); plt.close(fig)
