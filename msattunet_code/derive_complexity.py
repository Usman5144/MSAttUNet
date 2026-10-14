"""Source-derived structural count for the frozen 256x256 Keras models.
Analytical MACs for Conv2D and Dense only. bn/relu/pool/resize/elementwise excluded.
No tensorflow dependency. Cross-validated against frozen model.count_params log.
"""
from dataclasses import dataclass
from math import ceil
import csv
from pathlib import Path

@dataclass
class Cost:
    model:str
    params:int=0
    nontrainable:int=0
    macs:int=0
    conv_layers:int=0
    dense_layers:int=0
    def conv(self,h,wi,ci,co,k=3):
        self.params+=(k*k*ci+1)*co
        self.macs+=h*wi*k*k*ci*co
        self.conv_layers+=1
    def dense(self,ci,co):
        self.params+=(ci+1)*co
        self.macs+=ci*co
        self.dense_layers+=1
    def bn(self,channels):
        self.params+=4*channels
        self.nontrainable+=2*channels
    def block(self,h,co,ci,res=False):
        if res:
            self.conv(h,h,ci,co,1); self.bn(co)
        self.conv(h,h,ci,co); self.bn(co)
        self.conv(h,h,co,co); self.bn(co)
        return co
    def att(self,h,co):
        half=max(co//2,8)
        self.conv(h,h,co,half,1) # theta skip
        self.conv(h,h,co,half,1) # phi gate
        self.conv(h,h,half,1,1)  # psi
    def up(self,h,ci,co,attention=False, bn=False):
        self.conv(h,h,ci,co,2)
        if bn:self.bn(co)
        if attention:self.att(h,co)
        return co

def baseline(model):
    c=Cost(model)
    f=32
    base=[32,64,128,256,512]
    prev=3
    for level,out in enumerate(base):
        c.block(256//(2**level),out,prev,res=(model=='resunet'))
        prev=out
    if model=='adaptive_msattunet':
        ci=512;co=256;h=16
        # local 1x1, three dilated 3x3, global 1x1 at 1x1
        c.conv(h,h,ci,co,1)
        for _ in [1,2,4]:c.conv(h,h,ci,co,3)
        c.conv(1,1,ci,co,1)
        c.dense(ci,64);c.dense(64,5)
        c.conv(h,h,co,co,1) # fusion projection
        c.conv(h,h,ci,co,1) # residual projection
        prev=256
    for level,out in enumerate([256,128,64,32]):
        h=32*(2**level)
        c.up(h,prev,out,attention=model in ('attunet','adaptive_msattunet'))
        c.block(h,out,out+out,res=model=='resunet')
        prev=out
    c.conv(256,256,32,1,1)
    return c

def unetpp():
    c=Cost('unetpp')
    for level,co in enumerate([32,64,128,256,512]):
        h=256//(2**level);ci=3 if level==0 else [32,64,128,256][level-1]
        c.block(h,co,ci)
    # x01,x11,x21,x31, where up is from one lower level at same resolution
    maps = { (i,0): 32*(2**i) for i in range(5) }
    for j in range(1,5):
        for i in range(5-j):
            h=256//(2**i); out=32*(2**i)
            ci_lower=maps[(i+1,j-1)]
            c.up(h,ci_lower,out,bn=True)
            ci = (j+1)*out
            c.block(h,out,ci)
            maps[(i,j)]=out
    c.conv(256,256,32,1,1)
    return c

if __name__=='__main__':
    logged={'unet':7771873,'resunet':8127489,'attunet':7859637,'unetpp':9060097,'adaptive_msattunet':11630138}
    results=[baseline('unet'),baseline('resunet'),baseline('attunet'),unetpp(),baseline('adaptive_msattunet')]
    print('Model, total_params, trainable_params, nontrainable_params, Conv+Dense MACs, Approx. 2xMAC GFLOPs, validated')
    rows=[]
    for cost in results:
        ok=(cost.params==logged[cost.model])
        rows.append({'model':cost.model,'total_params':cost.params,'trainable_params':cost.params-cost.nontrainable,
        'nontrainable_params':cost.nontrainable,'conv_dense_MACs':cost.macs,'conv_dense_GFLOPs_2xMAC':round(2*cost.macs/1e9,3),'matches_frozen_log':ok})
        print(cost.model, cost.params, cost.params-cost.nontrainable,cost.nontrainable,cost.macs,round(2*cost.macs/1e9,3), ok, sep=', ')
    if not all(r['matches_frozen_log'] for r in rows):
        raise SystemExit('Validation failed: structural counts do NOT agree with frozen log. Do not publish.')
    p=Path('complexity_estimates.csv')
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print('saved',p)
