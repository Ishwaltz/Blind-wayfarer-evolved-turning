"""Policies receive only the eight-field sensor/command record in engine.py."""
import math
import numpy as np

from engine import ACTIONS, CONFIG, GROUPS

ALL_GROUPS = list(GROUPS)
ENCODED = {'heading':[0,1,2,3], 'progress':[4,5], 'contact_stage':[6,9],
           'previous_action':[7], 'turn_counter':[8]}
NAMES = ['sin_heading_error','cos_heading_error','sin_heading_change','cos_heading_change',
         'log_forward_commands','log_elapsed_cycles','blocked','previous_angle_scaled',
         'signed_log_turn_counter','first_recovery_turn']


def encoded_record(record, groups=ALL_GROUPS):
    # Counts and the full signed counter remain monotonic, not clipped or wrapped.
    a,b,c,d,e,f,g,h = record
    a,b = math.radians(a), math.radians(b)
    full = (math.sin(a),math.cos(a),math.sin(b),math.cos(b),
            math.log1p(max(0,c))/math.log(101), math.log1p(max(0,d))/math.log(101),
            float(e),(float(f)-30)/20,math.copysign(math.log1p(abs(g)/30)/math.log(13),g),float(h))
    indices = sorted(i for group in groups for i in ENCODED[group])
    return np.asarray([full[i] for i in indices],dtype=np.float32)


def encode(history, length=1, groups=ALL_GROUPS):
    n = sum(len(ENCODED[g]) for g in groups)
    out = np.zeros((length,n+1),dtype=np.float32)
    for lag in range(min(length,len(history))):
        out[lag,:n] = encoded_record(history[-1-lag],groups)
        out[lag,n] = 1
    return out.ravel()


def names(length,groups=ALL_GROUPS):
    indices = sorted(i for g in groups for i in ENCODED[g])
    return ['lag%d_%s'%(lag,n) for lag in range(length) for n in [NAMES[i] for i in indices]+['present']]


def shapes(spec):
    n = sum(len(ENCODED[g]) for g in spec.get('groups',ALL_GROUPS))
    h = CONFIG['evolution']['hidden_size']
    if spec['kind']=='tree':
        return [(7,), (7,), (8,9)]
    return [(h,n)] + ([(h,h)] if spec['kind']=='recurrent' else []) + [(h,),(9,h),(9,)]


def unpack(genome,spec):
    out=[]; offset=0
    for shape in shapes(spec):
        size=int(np.prod(shape)); out.append(genome[offset:offset+size].reshape(shape)); offset+=size
    if offset != len(genome): raise ValueError('genome size mismatch')
    return out


def fixed_genome(spec,angle=30):
    genome=np.zeros(sum(int(np.prod(s)) for s in shapes(spec)),np.float32)
    parts=unpack(genome,spec)
    if spec['kind']=='tree':
        parts[-1][:,list(ACTIONS).index(angle)]=1
    else:
        parts[-1][list(ACTIONS).index(angle)]=1
    return genome


class Neural:
    def __init__(self,genome,spec):
        self.spec=spec; self.groups=spec.get('groups',ALL_GROUPS)
        parts=unpack(genome,spec)
        self.w_in=parts[0]
        self.w_mem=parts[1] if spec['kind']=='recurrent' else None
        self.bias,self.w_out,self.out_bias=parts[-3:]
        self.hidden=np.zeros(CONFIG['evolution']['hidden_size'],np.float32)
    def choose(self,history):
        z=self.w_in @ encoded_record(history[-1],self.groups)+self.bias
        if self.w_mem is not None: z=z+self.w_mem @ self.hidden
        self.hidden=np.tanh(z)
        return int(ACTIONS[np.argmax(self.w_out @ self.hidden+self.out_bias)])


class EvolvedTree:
    def __init__(self,genome,spec):
        self.spec=spec; self.groups=spec.get('groups',ALL_GROUPS)
        self.length=spec.get('history',2)
        features,self.thresholds,outputs=unpack(genome,spec)
        self.features=np.floor(np.abs(features)).astype(int) % len(names(self.length,self.groups))
        self.actions=ACTIONS[np.argmax(outputs,axis=1)]
    def choose(self,history):
        x=encode(history,self.length,self.groups); node=0
        while node<7:
            node=2*node+1+int(x[self.features[node]]>self.thresholds[node])
        return int(self.actions[node-7])


class DistilledTree:
    def __init__(self,model,length,groups=ALL_GROUPS):
        self.features=model.tree_.feature.copy(); self.thresholds=model.tree_.threshold.copy()
        self.left=model.tree_.children_left.copy(); self.right=model.tree_.children_right.copy()
        self.actions=model.classes_[np.argmax(model.tree_.value[:,0,:],axis=1)].astype(int)
        self.length=length; self.groups=groups
    def choose(self,history):
        x=encode(history,self.length,self.groups); node=0
        while self.features[node]>=0:
            node=self.left[node] if x[self.features[node]]<=self.thresholds[node] else self.right[node]
        return int(self.actions[node])


class RandomPolicy:
    def __init__(self,probs,seed): self.probs=probs; self.rng=np.random.RandomState(seed)
    def choose(self,history): return int(self.rng.choice(ACTIONS,p=self.probs))


def make_policy(genome,spec):
    return EvolvedTree(genome,spec) if spec['kind']=='tree' else Neural(genome,spec)


def initial_population(spec,seed,count,warm=None):
    rng=np.random.RandomState(seed)
    pop=[fixed_genome(spec,int(a)) for a in ACTIONS]
    while len(pop)<count:
        g=fixed_genome(spec,30)
        parts=unpack(g,spec)
        if spec['kind']=='tree':
            parts[0][:]=rng.randint(0,len(names(spec.get('history',2),spec.get('groups',ALL_GROUPS))),7)
            parts[1][:]=rng.uniform(-1,1.5,7)
            parts[-1][:]=rng.normal(0,.5,parts[-1].shape)
        else:
            for part in parts:
                part[:]=rng.normal(0,.6/math.sqrt(max(1,part.shape[-1])),part.shape)
            if len(pop)%3==0: parts[-1][4]+=.5
            elif len(pop)%3==1: parts[-1][rng.randint(9)]+=.5
        pop.append(g)
    if warm is not None:
        pop[-1]=warm.copy()
        for i in range(1,min(8,count-9)):
            pop[-1-i]=warm+rng.normal(0,.05,len(warm)).astype(np.float32)
    return np.stack(pop)


def offspring(pop,spec,strict_ranking,explore_ranking,seed,sigma):
    rng=np.random.RandomState(seed)
    # Four reliability-ranked and four cycle-cost-ranked parents. Exploration can
    # have failures; final selection never substitutes speed for reliability.
    parents=list(dict.fromkeys(list(strict_ranking[:4])+list(explore_ranking[:4])))
    result=[fixed_genome(spec,30)]+[pop[i].copy() for i in parents]
    while len(result)<len(pop):
        parent=pop[parents[rng.randint(len(parents))]]
        scale=sigma*(3 if rng.rand()<.12 else 1)
        child=parent+rng.normal(0,scale,len(parent)).astype(np.float32)
        if spec['kind']=='tree':
            f,t,_=unpack(child,spec)
            mask=rng.rand(7)<.2
            f[mask]=rng.randint(0,len(names(spec.get('history',2),spec.get('groups',ALL_GROUPS))),mask.sum())
        result.append(child)
    return np.stack(result[:len(pop)])


def reduce_genome(genome,source,target):
    """Remove absent input columns; recurrent state has to be re-trained/evaluated."""
    old=unpack(genome,source); new=unpack(fixed_genome(target),target)
    source_idx=sorted(i for g in source.get('groups',ALL_GROUPS) for i in ENCODED[g])
    target_idx=sorted(i for g in target['groups'] for i in ENCODED[g])
    new[0][:]=old[0][:,[source_idx.index(i) for i in target_idx]]
    for a,b in zip(new[1:],old[1:]): a[:]=b
    return np.concatenate([p.ravel() for p in new]).astype(np.float32)


def tree_definition(policy):
    feature_names=names(policy.length,policy.groups)
    if isinstance(policy,EvolvedTree):
        def node(i):
            if i>=7: return {'angle':int(policy.actions[i-7])}
            left,right=node(i*2+1),node(i*2+2)
            if left==right: return left
            return {'feature':int(policy.features[i]),'name':feature_names[policy.features[i]],
                    'threshold':float(policy.thresholds[i]),'left':left,'right':right}
    else:
        def node(i):
            if policy.features[i]<0: return {'angle':int(policy.actions[i])}
            left,right=node(policy.left[i]),node(policy.right[i])
            if left==right: return left
            return {'feature':int(policy.features[i]),'name':feature_names[policy.features[i]],
                    'threshold':float(policy.thresholds[i]),'left':left,'right':right}
    return dict(history=policy.length,groups=policy.groups,tree=node(0))
