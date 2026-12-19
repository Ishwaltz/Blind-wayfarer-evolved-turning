"""Plot the two saved failure replays and recorded learning-curve summaries."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
ROOT=Path(__file__).resolve().parents[1];REF=ROOT/'results/reference'
def main():
 fig,axes=plt.subplots(1,2,figsize=(9,5))
 env=ROOT/'data/demo/final_public_generator_0185_g2300185'
 meta=json.loads((env/'metadata.json').read_text())
 for ax,trial in zip(axes,[1,3]):
  d=json.loads((REF/'failure_replays'/f'layout185_trial{trial}.json').read_text());ax.imshow(plt.imread(env/'map.png'))
  for xy,radius,*_ in meta['trees']:ax.add_patch(Circle(xy,radius,color='black'))
  for method,color in [('baseline','#1766a1'),('tree','#d76516')]:
   points=np.array(d[method]['trajectory']);ax.plot(points[:,0],points[:,1],lw=.7,color=color,label='Fixed 30°' if method=='baseline' else 'Extracted tree')
  ax.set_xlim(0,1000);ax.set_ylim(1000,0);ax.set_title(f'Layout 185, noise trial {trial}');ax.set_xticks([]);ax.set_yticks([])
 axes[0].legend();fig.tight_layout();fig.savefig(ROOT/'figures/layout185_timeouts.png',dpi=180);plt.close(fig)
 rows=list(csv.DictReader((REF/'training_history.csv').open()));fig,axes=plt.subplots(1,2,figsize=(10,4))
 for ax,kind in zip(axes,['stateless','recurrent']):
  for run in sorted({r['run'] for r in rows if r['run'].startswith(kind+'_run')}):
   group=[r for r in rows if r['run']==run];ax.plot([int(r['generation']) for r in group],[float(r['cycle_change']) for r in group],lw=.8,label=run.rsplit('_',1)[-1])
  ax.axhline(0,color='grey',lw=.6);ax.set_title('Feedforward' if kind=='stateless' else 'Recurrent');ax.set_xlabel('Generation');ax.set_ylabel('Best ranked training cycle change');ax.legend()
 fig.suptitle('Rotating training batches; curves are not held-out improvement');fig.tight_layout();fig.savefig(ROOT/'figures/learning_curves.png',dpi=180);plt.close(fig)
 print('Saved failure trajectories and learning-curve summaries plotted.')
if __name__=='__main__':main()
