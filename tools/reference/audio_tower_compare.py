#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice AUDIO-2: Gemma 4 E4B's audio tower, the HF safetensors release against the mmproj.

    audio_tower_compare.py MMPROJ.gguf MODEL.safetensors

Reads both headers and tensors (numpy only, no model code) and compares every
audio tensor of the mmproj with the release's tensor of the same role: equal
values (the mmproj holds some BF16 tensors widened to F32), but for
per_dim_scale, which the mmproj stores as softplus(per_dim_scale). Prints the
pair count, the unequal ones and the scales' largest difference from softplus
in binary64. Run: .
"""
import struct, sys, json
import numpy as np

G, H = sys.argv[1], sys.argv[2]
f=open(G,'rb'); r=lambda fmt:struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))
f.read(4); ver,nt,nk=r('IQQ')
def s():
    n,=r('Q'); return f.read(n).decode()
def val(t):
    if t==8: return s()
    if t==9:
        et,=r('I'); n,=r('Q'); [val(et) for _ in range(n)]; return
    return r({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t])[0]
align=32
for _ in range(nk):
    k=s(); t,=r('I'); v=val(t)
    if k=='general.alignment': align=v
T={}
for _ in range(nt):
    n=s(); nd,=r('I'); dims=r('Q'*nd); t,o=r('IQ'); T[n]=(dims,t,o)
pos=f.tell(); base=(pos+align-1)//align*align
def g(n):
    dims,t,o=T[n]; cnt=int(np.prod(dims)); f.seek(base+o)
    if t==30: return np.frombuffer(f.read(cnt*2),dtype='<u2').reshape(dims[::-1])
    if t==0: return np.frombuffer(f.read(cnt*4),dtype='<f4').reshape(dims[::-1])
    raise Exception(t)
hf=open(H,'rb'); n,=struct.unpack('<Q',hf.read(8)); hh=json.loads(hf.read(n)); hb=8+n
def h(n):
    m=hh[n]; a,b=m['data_offsets']; hf.seek(hb+a); d=hf.read(b-a); assert m['dtype']=='BF16'
    return np.frombuffer(d,dtype='<u2').reshape(m['shape'])
def f32(u): return (u.astype(np.uint32)<<16).view(np.float32)
def show(gn,hn,fn=None):
    a=g(gn); b=h(hn)
    if a.dtype==np.float32: A=a
    else: A=f32(a)
    B=f32(b)
    if fn: B=fn(B)
    same = A.size==B.size and np.array_equal(A.reshape(-1),B.reshape(-1))
    mx=np.abs(A.reshape(-1)-B.reshape(-1)).max() if A.size==B.size else None
    print(gn,a.shape,hn,b.shape,'EQ' if same else f'DIFF maxabs={mx}')

P='model.audio_tower.'
L=P+'layers.%d.'
lin={'ffn_up':'feed_forward1.ffw_layer_1','ffn_down':'feed_forward1.ffw_layer_2','ffn_up_1':'feed_forward2.ffw_layer_1','ffn_down_1':'feed_forward2.ffw_layer_2','attn_q':'self_attn.q_proj','attn_k':'self_attn.k_proj','attn_v':'self_attn.v_proj','attn_out':'self_attn.post','conv_pw1':'lconv1d.linear_start','conv_pw2':'lconv1d.linear_end'}
pairs=[]
for n in range(12):
    for gk,h_ in lin.items():
        pairs.append((f"a.blk.{n}.{gk}.weight",(L%n)+h_+".linear.weight"))
        for c in ('input_min','input_max','output_min','output_max'):
            pairs.append((f'a.blk.{n}.{gk}.{c}',(L%n)+h_+'.'+c))
    for gk,h_ in {'ffn_norm':'feed_forward1.pre_layer_norm','ffn_post_norm':'feed_forward1.post_layer_norm','ffn_norm_1':'feed_forward2.pre_layer_norm','ffn_post_norm_1':'feed_forward2.post_layer_norm','attn_pre_norm':'norm_pre_attn','attn_post_norm':'norm_post_attn','conv_norm':'lconv1d.pre_layer_norm','norm_conv':'lconv1d.conv_norm','ln2':'norm_out'}.items():
        pairs.append((f'a.blk.{n}.{gk}.weight',(L%n)+h_+'.weight'))
    pairs.append((f'a.blk.{n}.attn_k_rel.weight',(L%n)+'self_attn.relative_k_proj.weight'))
    pairs.append((f'a.blk.{n}.conv_dw.weight',(L%n)+'lconv1d.depthwise_conv1d.weight'))
pairs+= [('a.input_projection.weight',P+'subsample_conv_projection.input_proj_linear.weight'),('a.conv1d.0.weight',P+'subsample_conv_projection.layer0.conv.weight'),('a.conv1d.1.weight',P+'subsample_conv_projection.layer1.conv.weight'),('a.conv1d.0.norm.weight',P+'subsample_conv_projection.layer0.norm.weight'),('a.conv1d.1.norm.weight',P+'subsample_conv_projection.layer1.norm.weight'),('a.pre_encode.out.weight',P+'output_proj.weight'),('a.pre_encode.out.bias',P+'output_proj.bias'),('mm.a.input_projection.weight','model.embed_audio.embedding_projection.weight')]
eq=0;bad=[]
for gn,hn in pairs:
    a=g(gn); b=h(hn)
    A=a if a.dtype==np.float32 else f32(a); B=f32(b)
    if A.size==B.size and np.array_equal(A.reshape(-1),B.reshape(-1)): eq+=1
    else: bad.append(gn)
sp=lambda x: np.log1p(np.exp(x.astype(np.float64)))
mx=0
for n in range(12):
    A=g(f'a.blk.{n}.per_dim_scale.weight').astype(np.float64); B=sp(f32(h((L%n)+'self_attn.per_dim_scale')))
    mx=max(mx,np.abs(A-B).max())
print('pairs',len(pairs),'equal',eq,'bad',bad,'per_dim max abs diff (12 blocks)',mx)
gg=set(k for k in T if k.startswith('a.') or k.startswith('mm.a'))
cov=set(p[0] for p in pairs)|{f'a.blk.{n}.per_dim_scale.weight' for n in range(12)}
print('gguf audio tensors',len(gg),'unmapped',sorted(gg-cov)[:5])
