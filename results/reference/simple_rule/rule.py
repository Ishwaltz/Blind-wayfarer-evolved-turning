"""Standalone selected rule; put rule.json beside this file. Standard library only."""
import json
import math
import struct
from pathlib import Path

RULE=json.loads(Path(__file__).with_name('rule.json').read_text())
GROUPS={'heading':[0,1,2,3],'progress':[4,5],'contact_stage':[6,9],
        'previous_action':[7],'turn_counter':[8]}

def choose_angle(history):
    indices=sorted(i for g in RULE['groups'] for i in GROUPS[g]); x=[]
    for lag in range(RULE['history']):
        if lag>=len(history): x.extend([0.]*(len(indices)+1)); continue
        a,b,c,d,e,f,g,h=history[-1-lag]
        a,b=math.radians(a),math.radians(b)
        full=[math.sin(a),math.cos(a),math.sin(b),math.cos(b),
              math.log1p(max(0,c))/math.log(101),math.log1p(max(0,d))/math.log(101),
              float(e),(float(f)-30)/20,math.copysign(math.log1p(abs(g)/30)/math.log(13),g),float(h)]
        x.extend(struct.unpack('f',struct.pack('f',full[i]))[0] for i in indices)
        x.append(1.)
    node=RULE['tree']
    while 'angle' not in node:
        node=node['left'] if x[node['feature']]<=node['threshold'] else node['right']
    return node['angle']
