"""Portable, non-pickle Flax-layout float32 parameter format shared with MLX."""
import numpy as np
from app.neural_features import KDIM, EDIM, TOKEN_DIM

def shapes():
    d={}
    def dense(name,i,o):d.update({name+'/kernel':(i,o),name+'/bias':(o,)})
    def norm(name):d.update({name+'/scale':(64,),name+'/bias':(64,)})
    dense('visit_encoder',TOKEN_DIM-1,64)
    for l in range(2):
        norm(f'norm{l}');norm(f'ffnorm{l}')
        for name in ('q','k','v','out'):dense(f'{name}{l}',64,64)
        dense(f'ff{l}',64,128);dense(f'ffout{l}',128,64)
    dense('vehicle_encoder',KDIM,64);dense('edge_encoder',EDIM,64)
    dense('cross_query',128,64);dense('cross_key',64,64);dense('cross_value',64,64)
    return d

def validate(p):
    expected=shapes();head=[n for n in ('Dense_0','Dense_1') if np.shape(p.get(n+'/kernel'))==(320,64)]
    if len(head)!=1:raise ValueError('unexpected Flax hidden head layout')
    h=head[0];o='Dense_1' if h=='Dense_0' else 'Dense_0'
    expected.update({h+'/kernel':(320,64),h+'/bias':(64,),o+'/kernel':(64,1),o+'/bias':(1,)})
    if set(p)!=set(expected):raise ValueError('parameter keys mismatch')
    for key,shape in expected.items():
        a=np.asarray(p[key]);
        if a.shape!=shape or a.dtype!=np.float32 or not np.isfinite(a).all():raise ValueError('invalid weight '+key)
    return h,o

def flatten(p):return {f'{layer}/{key}':np.asarray(value,dtype=np.float32) for layer,items in p['params'].items() for key,value in items.items()}
def unflatten(p):
    validate(p);out={}
    for name,value in p.items():
        layer,key=name.split('/');out.setdefault(layer,{})[key]=value
    return {'params':out}
def save(path,p):
    validate(p);np.savez(path,**p)
def load(path):
    with np.load(path,allow_pickle=False) as f:p={key:f[key] for key in f.files}
    validate(p);return p
