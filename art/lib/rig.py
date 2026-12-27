"""Shared 32-bone humanoid skeleton with per-race proportions, plus automatic weights."""
import numpy as np
from sdf import V,nrm
BONES=['root','pelvis','spine1','spine2','chest','neck','head','jaw','clav_l','uparm_l','loarm_l','hand_l','clav_r','uparm_r','loarm_r','hand_r','thigh_l','calf_l','foot_l','toe_l','thigh_r','calf_r','foot_r','toe_r','wpn_r','wpn_l','aux','prop','cape1','cape2','skirt_f','skirt_b']
IX={b:i for i,b in enumerate(BONES)}
PAR=[-1,0,1,2,3,4,5,6,4,8,9,10,4,12,13,14,1,16,17,18,1,20,21,22,15,11,4,4,4,28,1,1]
MIR=np.array([IX[b[:-2]+('_r' if b.endswith('_l') else '_l')] if b[-2:] in('_l','_r') else IX[b] for b in BONES])
def seg(p,a,b):
    d=b-a; t=np.clip(((p-a)@d)/(d@d+1e-12),0,1); return np.linalg.norm(p-(a+t[:,None]*d),axis=1),t
class Rig:
    """all numbers in metres for the finished creature"""
    def __init__(s,name,leg=.945,torso=.517,shoulder=.198,uarm=.290,farm=.262,neck=.11,head=.24,hipw=.098,stance=.06,hand=.62,foot=1.,hunch=0.,girth=1.,yaw=0,armout=(.62,.06,-.78),armlow=(.54,-.20,-.82)):
        s.name=name; s.leg,s.tors,s.sw,s.ua,s.fa,s.hand,s.headh,s.girth,s.foot=leg,torso,shoulder,uarm,farm,hand,head,girth,foot; s.hunch=hunch
        z0=leg; ch=z0+torso; J={}; y=lambda t:-hunch*t**1.6     # spine leans forward by `hunch` metres at the shoulders
        J['root']=V(0,0,0); J['pelvis']=V(0,.015,z0+.015); J['spine1']=V(0,.015+y(.25),z0+torso*.24); J['spine2']=V(0,.015+y(.48),z0+torso*.47); J['chest']=V(0,.02+y(.72),z0+torso*.72)
        J['neck']=V(0,.02+y(1.08),ch+.048*torso/.517); J['head']=J['neck']+V(0,-.02-hunch*.35,neck); J['headtop']=J['head']+V(0,-.01,head); J['jaw']=J['head']+V(0,-head*.18,head*.12)
        for l,m in(('_l',1),('_r',-1)):
            S=V(m*shoulder,.02+y(1.),ch); E=S+nrm(V(m*armout[0],armout[1],armout[2]))*uarm; W=E+nrm(V(m*armlow[0],armlow[1],armlow[2]))*farm; J['clav'+l]=V(m*.035*shoulder/.198,.0+y(1.),ch+.013); J['uparm'+l]=S; J['loarm'+l]=E; J['hand'+l]=W
            hw=hipw; h=V(m*hw,.005,leg); an=V(m*(hw+stance),.035,.095*foot); kn=(h*.488+an*.512); kn=V(m*(hw+stance*.66),-.012,kn[2]); J['thigh'+l],J['calf'+l],J['foot'+l]=h,kn,an; J['toe'+l]=V(m*(hw+stance*1.15),-.105*foot,.032*foot); J['toeend'+l]=V(m*(hw+stance*1.3),-.205*foot,.028*foot)
        s.J=J; s.Hf={}
        for l in('l','r'):
            w,d,n,t=s.handframe(l); s.Hf[l]=(w,np.stack([d,n,t],1)); g=w+(d*.105-n*.045)*hand; J['wpn_'+l]=g
        J['aux']=J['wpn_r'].copy(); J['prop']=J['wpn_l'].copy(); g=girth
        J['cape1']=V(0,.10*g+y(1.),ch-.03); J['cape2']=V(0,.20*g+y(.8),ch-.42*torso/.517); J['cape3']=V(0,.30*g,ch-1.0*torso/.517)
        J['skirt_f']=V(0,-.10*g,leg+.02); J['skirt_b']=V(0,.12*g,leg+.02)
        s.head_pos=np.array([J[b] for b in BONES]); s.mirror=MIR
        s.tails={'pelvis':J['spine1'],'spine1':J['spine2'],'spine2':J['chest'],'chest':J['neck'],'neck':J['head'],'head':J['headtop'],'jaw':J['jaw']+V(0,-.06,0),**{b+l:J[c+l] for l in('_l','_r') for b,c in(('clav','uparm'),('uparm','loarm'),('loarm','hand'),('thigh','calf'),('calf','foot'),('foot','toe'),('toe','toeend'))},'cape1':J['cape2'],'cape2':J['cape3'],'skirt_f':J['skirt_f']-V(0,0,.4),'skirt_b':J['skirt_b']-V(0,0,.4)}
        for l in('l','r'): s.tails['hand_'+l]=J['wpn_'+l]; s.tails['wpn_'+l]=J['wpn_'+l]+s.Hf[l][1][:,2]*.15
        s.tails.update(root=V(0,-.2,0),aux=J['aux']+V(0,0,.1),prop=J['prop']+V(0,0,.1))
    def handframe(s,side):
        """wrist, d (to the knuckles), n (back of the hand), t (thumb side / grip axis)"""
        J=s.J; l='_'+side; m=1 if side=='l' else -1; w,e=J['hand'+l],J['loarm'+l]; d=nrm(nrm(w-e)+V(0,.06,-.03)); n=nrm(V(m*.80,.10,.60)); n=nrm(n-d*(n@d)); t=np.cross(d,n); t=t if t[1]<0 else -t; return w,d,n,t
    def grip(s,side): return s.J['wpn_'+side], s.Hf[side][1]
    def weights(s,spec,p):
        """spec: 'bone' | ('auto',[bones],power) | ('chain',[bones],[pts],width) | callable(p)->{bone:w}"""
        n=len(p); R=np.zeros((n,32)); J=s.J
        if callable(spec): d=spec(p)
        elif isinstance(spec,str): d={spec:1.}
        elif spec[0]=='auto':
            d={}; k=spec[2] if len(spec)>2 else 6
            for b in spec[1]: q,_=seg(p,J[b],s.tails[b]); d[b]=1/(q/(1.6 if b in('chest','pelvis','spine1','spine2') else 1.)+.012)**k
        elif spec[0]=='z': d=s.zchain(p,spec[1])
        elif spec[0]=='arm':
            l='_'+spec[1]; d=s.limbchain(p,['chest','uparm'+l,'loarm'+l,'hand'+l],[J['clav'+l],J['uparm'+l],J['loarm'+l],J['hand'+l],s.tails['hand'+l]],spec[2] if len(spec)>2 else .045)
        elif spec[0]=='leg':
            l='_'+spec[1]; d=s.limbchain(p,['pelvis','thigh'+l,'calf'+l,'foot'+l],[J['thigh'+l]+V(0,0,.2),J['thigh'+l],J['calf'+l],J['foot'+l],J['foot'+l]-V(0,0,.2)],spec[2] if len(spec)>2 else .06)
        elif spec[0]=='mix': d={}; [d.__setitem__(b,w) for b,w in spec[1].items()]
        elif spec[0]=='skirt': d=s.skirt(p,*spec[1:])
        elif spec[0]=='cape':
            z=p[:,2]; a=1-np.clip((J['cape1'][2]-z)/.10+.5,0,1); b=np.clip((J['cape2'][2]-z)/.30+.5,0,1); d={'chest':a,'cape1':(1-a)*(1-b),'cape2':(1-a)*b}
        elif spec[0]=='foot':
            l='_'+spec[1]; y=p[:,1]; t=np.clip((J['toe'+l][1]-y)/.06+.5,0,1); z=np.clip((p[:,2]-J['foot'+l][2]-.02)/.08,0,1); d={'toe'+l:t*(1-z),'foot'+l:(1-t)*(1-z),'calf'+l:z}
        for b,w in d.items(): R[:,IX[b]]+=w
        i=np.argsort(-R,1)[:,:4]; w=np.take_along_axis(R,i,1); w/=w.sum(1,keepdims=True)+1e-12; return i.astype(np.uint8),w
    def zchain(s,p,bones):
        z=p[:,2]; J=s.J; c=[(J[b][2]+s.tails[b][2])/2 for b in bones]; t=np.interp(z,c,np.arange(len(bones))); return {b:np.clip(1-np.abs(t-i),0,1) for i,b in enumerate(bones)}
    def limbchain(s,p,bones,pts,w):
        """planes at the joints with smooth falloff"""
        k=[]; 
        for i in range(1,len(bones)):
            a,b,c=pts[i-1],pts[i],pts[i+1]; n=nrm(nrm(b-a)+nrm(c-b)); x=((p-b)@n)/w; x=np.clip(x*.5+.5,0,1); k.append(x*x*(3-2*x))
        d={}; r=np.ones(len(p))
        for i,b in enumerate(bones):
            q=k[i] if i<len(k) else np.zeros(len(p)); d[b]=r*(1-q); r=r*q
        return d
    def skirt(s,p,stiff=1.,fb=True):
        """cloth from the belt down: follows thighs at the sides, skirt bones front and back"""
        J=s.J; z=p[:,2]; dn=np.clip((J['skirt_f'][2]-z)/.16,0,1); dn=dn*dn*(3-2*dn); a=np.arctan2(p[:,0],-(p[:,1]-.01)); f=np.clip(1-np.abs(a)/.95,0,1); b=np.clip(1-(np.pi-np.abs(a))/.95,0,1); f,b=(np.sqrt(f),np.sqrt(b)) if fb else (f*0,b*0); L=np.clip(p[:,0]/.10*.5+.5,0,1); sd=np.clip(1-f-b,0,1); T=.72*stiff
        return {'pelvis':1-dn*(f+b+sd*T),'skirt_f':dn*f,'skirt_b':dn*b,'thigh_l':dn*sd*T*L,'thigh_r':dn*sd*T*(1-L)}
# ---------------------------------------------------------------- races
RIGS=dict(
 human=Rig('human'),
 elf=Rig('elf',leg=1.02,torso=.525,shoulder=.186,uarm=.302,farm=.280,hipw=.092,hand=.60,head=.235,neck=.125,girth=.92),
 dwarf=Rig('dwarf',leg=.60,torso=.475,shoulder=.235,uarm=.235,farm=.225,hipw=.115,stance=.085,hand=.70,head=.27,neck=.055,foot=1.12,girth=1.25),
 ork=Rig('ork',leg=.93,torso=.62,shoulder=.315,uarm=.355,farm=.335,hipw=.135,stance=.12,hand=.95,head=.30,neck=.09,foot=1.25,hunch=.14,girth=1.5),
 goblin=Rig('goblin',leg=.55,torso=.36,shoulder=.150,uarm=.225,farm=.215,hipw=.075,stance=.06,hand=.60,head=.27,neck=.06,foot=1.05,hunch=.07,girth=.85),
 gor=Rig('gor',leg=1.00,torso=.56,shoulder=.245,uarm=.315,farm=.300,hipw=.112,stance=.08,hand=.76,head=.28,neck=.10,foot=1.0,hunch=.08,girth=1.2),
 giant=Rig('giant',leg=1.35,torso=1.06,shoulder=.56,uarm=.66,farm=.64,hipw=.25,stance=.17,hand=1.75,head=.50,neck=.12,foot=2.0,hunch=.30,girth=2.5),
)
