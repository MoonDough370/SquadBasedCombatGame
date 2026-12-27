"""Joint positions, bone names and hierarchy. The first bones carry the same names and rest places as art/lib/rig.py 'human',
so the game's own human clips fit too; fingers and cloth chains are extra."""
import sys,os,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','lib'))
import rig as _rig
from field import V,nrm
class HeroRig(_rig.Rig):
    def __init__(s):
        super().__init__('hero'); J=s.J; J['neck']=V(0,.030,1.492); J['head']=V(0,.012,1.645); J['headtop']=V(0,.0,1.80); J['jaw']=V(0,-.012,1.672)
        s.pos=None; s.tails.update(chest=J['neck'],neck=J['head'],head=J['headtop'],jaw=V(0,-.10,1.60)); s.head_pos=np.array([J[b] for b in _rig.BONES])
RIG=HeroRig(); J=RIG.J
SKULL=J['head']+V(0,-.013,.030)          # skull origin: between the ear holes
SIDES=(('l',1),('r',-1))
# ---- hand: frame rows d (to the knuckles), n (back of the hand), t (thumb side)
FING=dict(index=(.024,.095,.0060,(.043,.026,.020)),middle=(.0065,.098,.0062,(.047,.030,.021)),ring=(-.0115,.091,.0056,(.043,.028,.021)),pinky=(-.028,.082,.0050,(.034,.020,.018)))
def hframe(l):
    w,d,n,t=RIG.handframe(l); return w,np.stack([d,n,t],1)
def bend(a):   # flexion in the hand frame: d turns towards -n
    a=np.radians(a); return np.array([[np.cos(a),np.sin(a),0],[-np.sin(a),np.cos(a),0],[0,0,1]])
FJ={}      # finger joints in the world, 4 points each: knuckle, middle, end, tip
for l,m in SIDES:
    w,F=hframe(l)
    for k,(t,L,r,ph) in FING.items():
        p=V(L,.004,t*1.12); a=0; q=[p]; sp=(t-.0)*.9
        for x,c in zip(ph,(14,20,14)): a+=c; q.append(q[-1]+bend(a)@V(1,0,sp)/np.hypot(1,sp)*x)
        FJ[k,l]=[w+F@i for i in q]
    q=[V(.018,-.012,.022)]; 
    for x,dr in((.046,(.70,-.34,.62)),(.034,(.86,-.36,.36)),(.027,(.90,-.42,.12))): q.append(q[-1]+nrm(dr)*x)
    FJ['thumb',l]=[w+F@i for i in q]
FN=('thumb','index','middle','ring','pinky')
# ---- names, parents, heads, tails
B=[]; 
def bone(n,p,h,t): B.append((n,p,np.asarray(h,float),np.asarray(t,float)))
bone('root',None,V(0,0,0),V(0,-.25,0))
for n,p in(('pelvis','root'),('spine1','pelvis'),('spine2','spine1'),('chest','spine2'),('neck','chest'),('head','neck'),('jaw','head')): bone(n,p,J[n],RIG.tails[n])
for l,_ in SIDES:
    for n,p in(('clav','chest'),('uparm','clav_'),('loarm','uparm_'),('hand','loarm_')): bone(f'{n}_{l}',p if p=='chest' else p+l,J[f'{n}_{l}'],RIG.tails[f'{n}_{l}'])
    bone('wpn_'+l,'hand_'+l,J['wpn_'+l],RIG.tails['wpn_'+l])
    for f in FN:
        for i in range(3): bone(f'{f}{i+1}_{l}',f'hand_{l}' if i==0 else f'{f}{i}_{l}',FJ[f,l][i],FJ[f,l][i+1])
for l,_ in SIDES:
    for n,p in(('thigh','pelvis'),('calf','thigh_'),('foot','calf_'),('toe','foot_')): bone(f'{n}_{l}',p if p=='pelvis' else p+l,J[f'{n}_{l}'],RIG.tails[f'{n}_{l}'])
# cloth chains: front and rear of the waist rag (left/right columns), cape rag from the left shoulder
CH={'ragf_l':(V(.055,-.128,1.000),V(.063,-.150,.84),V(.068,-.158,.68),V(.070,-.160,.52)),'ragf_r':(V(-.055,-.128,1.000),V(-.063,-.150,.84),V(-.068,-.158,.68),V(-.070,-.160,.52)),
    'ragb_l':(V(.060,.128,1.000),V(.070,.152,.83),V(.076,.165,.66),V(.080,.170,.48)),'ragb_r':(V(-.060,.128,1.000),V(-.070,.152,.83),V(-.076,.165,.66),V(-.080,.170,.48)),
    'cape_a':(V(.185,.125,1.440),V(.200,.165,1.19),V(.205,.195,.93),V(.205,.215,.66)),'cape_b':(V(.060,.142,1.420),V(.066,.180,1.18),V(.070,.208,.93),V(.070,.225,.66))}
for k,p in CH.items():
    for i in range(3): bone(f'{k}{i+1}',('pelvis' if k[0]=='r' else 'chest') if i==0 else f'{k}{i}',p[i],p[i+1])
NAMES=[b[0] for b in B]; IX={n:i for i,n in enumerate(NAMES)}; PARENT=[-1 if b[1] is None else IX[b[1]] for b in B]; HEAD=np.array([b[2] for b in B]); TAIL=np.array([b[3] for b in B])
