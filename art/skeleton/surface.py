"""Surface detail (displacement) and colour for every material. Colours are sRGB 0..1; the same functions drive the sculpt and the bake."""
from field import *
from layout import SKULL
import skull
def mix(a,b,t): t=np.asarray(t)[...,None] if np.ndim(t) else t; return np.asarray(a)*(1-t)+np.asarray(b)*t
def rgb(*c): return np.array(c,float)/255
class Ctx:
    def __init__(s,name,mat,axis,eyes=None,seed=0): s.name,s.mat,s.axis,s.eyes,s.seed=name,mat,axis,eyes,seed
def _along(X,ax,k):      # stretch noise along the bone
    return X-np.outer(X@ax,ax)*(1-k)
def cracks(X,f,w,warp=.35):
    q=X*f+warp*np.stack([noise(X+5,f*1.7),noise(X+11,f*1.7),noise(X+17,f*1.7)],-1); c=cell(q,1.); return 1-ss(0,w,c[:,1]-c[:,0])
def sutures(X):
    """the wriggling seams of the skull vault"""
    p=(X-SKULL)/skull.SC; wr=lambda f,a:a*(noise(p+3,f)+.6*noise(p+9,f*2.1)); w=.055
    cor=np.abs(p[:,1]+3.0-.35*(p[:,2]-9)+wr(2.6,.42)); sag=np.where(p[:,1]>-3.0,np.abs(p[:,0]+wr(2.8,.45)),9); lam=np.abs(p[:,2]-7.4+1.05*np.abs(p[:,0])*.9+wr(2.7,.5)); lam=np.where(p[:,1]>4,lam,9); sag=np.where((p[:,1]>4)&(p[:,2]<7.4),9,sag); sq=np.abs(np.hypot((p[:,1]-.2)/4.6,(p[:,2]-1.2)/4.1)-1)*4.2+np.abs(wr(2.2,.18)); sq=np.where((np.abs(p[:,0])>4.2)&(p[:,2]>1.6),sq,9); cor=np.where(p[:,2]>3.2,cor,9)
    return 1-ss(w*.4,w*2.2,np.minimum(np.minimum(cor,sag),np.minimum(lam,sq)))
def fracture(X):
    """cracks running away from the wound"""
    c=SKULL+V(3.35,-6.0,7.9)*skull.SC; d=X-c; r=np.linalg.norm(d,axis=1)/skull.SC; n=nrm(c-SKULL-V(0,-1.,3.6)*skull.SC); u=nrm(np.cross(n,[0,.2,1.])); v=np.cross(n,u); a=np.arctan2(d@v,d@u)+.30*noise(X,95.)+.12*noise(X,240.); o=np.zeros(len(X))
    for q,L in((.55,6.5),(2.15,4.),(3.75,7.),(-1.35,3.8)): da=np.abs((a-q+np.pi)%(2*np.pi)-np.pi)*r; o=np.maximum(o,(1-ss(.02,.10,da*(1+.0*r)))*ss(L,L*.45,r)*(r>.8))
    return o*ss(.030,.045,np.linalg.norm(X-SKULL-V(0,0,.05),axis=1))
def disp(c,X,fine=True):
    """metres carved away; fine=False keeps only what the mesh can carry"""
    m=c.mat; S=c.seed*3.1; Y=X+S
    if m=='bone':
        q=_along(Y,c.axis,.30); d=.00085*fbm(Y,55,3)+.0003*np.maximum(0,noise(Y,140)); cm=ss(.12,.55,noise(Y,22)); hd=c.name in('skull','mandible')
        if hd: d=.0006*fbm(Y,45,3); 
        if c.name=='skull': f=fracture(X); s=sutures(X)*ss(-.5,.1,noise(X,30)+.35); d+=.0016*f+.00055*s
        if fine:
            k=cracks(q,34 if hd else 55,.016)*cm; pit=np.maximum(0,noise(Y,620)-.42)*ss(-.1,.5,noise(Y,60)); d+=.00055*k+.0009*pit+.00016*fbm(q,520,3)+.00012*fbm(Y,1500,2)
        return d
    if m=='tooth': return (.00012*fbm(Y,500,3)+.0002*cracks(_along(Y,V(0,0,1),.3),160,.05)) if fine else .0001*fbm(Y,200,2)
    if m=='sinew': return .0006*fbm(_along(Y,c.axis,.12),320,3)+(.0003*fbm(Y,900,2) if fine else 0)
    if m in('iron','steel'):
        rust=ss(-.05,.45,fbm(Y,34,4)); d=.0005*fbm(Y,40,3)*(m=='iron'); ham=cell(Y,70 if m=='iron' else 1)[:,0]*(.00045 if m=='iron' else 0); d=d+ham
        if fine: d=d+rust*(.00028*fbm(Y,420,3)+.0006*np.maximum(0,noise(Y,330)-.3))+.00005*noise(Y,900)-.00016*rust
        return d
    if m=='leather': return .0004*fbm(Y,60,3)+((.00022*cracks(Y,150,.08)+.00010*fbm(Y,700,2)) if fine else 0)
    if m in('rag','cloth'):
        d=.0010*fbm(Y,60,3)+(0 if m=='rag' else .0046*(1-np.abs(noise(Y*np.array([1,1,2.6])+.25*np.stack([noise(Y+4,14)]*3,-1)*.1,30)))**3+.0022*(1-np.abs(noise(Y*np.array([1.8,1,1]),62)))**4)
        if fine: a,b=Y@nrm(V(1,.3,1)),Y@nrm(V(-1,.3,1)); d=d+.00026*(np.sin(a*3300)*np.sin(b*3300))+.0004*fbm(Y,260,3)
        return d
    if m=='wood': return .00025*fbm(_along(Y,c.axis,.05),700,3)
    return np.zeros(len(X))
AMP=dict(bone=.0032,tooth=.0004,sinew=.0012,iron=.0016,steel=.0006,leather=.001,rag=.0018,cloth=.0078,wood=.0004,eye=0.)
GLOW=np.array([.10,1.,.62])
def shade(c,X,N,ao,cav,cur):
    """ao: open 1..0 closed, cav: near-field occlusion, cur: curvature (+ridge, -hollow). -> srgb, roughness, metal, emissive(linear)"""
    m=c.mat; Y=X+c.seed*3.1; n=len(X); em=np.zeros((n,3)); me=np.zeros(n); z=X[:,2]
    dirt=np.clip(1-cav,0,1); grime=np.clip((1-ao)*1.1+dirt*.9+.35*fbm(Y,18,4)-.22,0,1); up=np.clip(N[:,2],0,1); ridge=np.clip(cur,0,1); hollow=np.clip(-cur,0,1)
    if m in('bone','tooth'):
        q=_along(Y,c.axis,.30); a=fbm(Y,9,4); b=fbm(Y,42,4); col=mix(rgb(190,174,140),rgb(156,132,94),ss(-.45,.55,a+.25*b)); col=mix(col,rgb(214,202,170),ss(.05,.7,-a+.4*b)*.55); w=fbm(Y+7,5,3); col=mix(col,rgb(112,82,50),ss(-.05,.55,w+.40*b+.2*fbm(q,120,3))*.72); col=mix(col,rgb(92,62,36),ss(.22,.7,b+.5*fbm(q,120,3))*.50); col=mix(col,rgb(166,160,146),ss(.15,.6,fbm(Y+21,12,3))*.35)
        col=mix(col,rgb(230,219,190),ridge*.50); gb=np.clip(grime*1.4+.14+.25*b-.2*ridge,0,1); col=mix(col,rgb(78,54,33),gb*.86); col=mix(col,rgb(36,23,14),np.clip(dirt*1.9-.25+hollow*.9,0,1)*.88)
        g=ss(.05,.5,fbm(Y+4,13,4))*(.35+.65*up)*(1-ridge); col=mix(col,rgb(80,86,48),g*.45)                                            # lichen
        foot=ss(.30,.02,z)*.65; hand=.45 if c.name[:2] in('ca','mc','ph') and c.name[:3]!='cal' else 0; col=mix(col,col*rgb(150,122,92),np.clip(foot+hand+.25*fbm(Y,30,3)*(foot+hand>0),0,1))      # grave soil
        if m=='bone':
            hd=c.name in('skull','mandible'); k=cracks(q,34 if hd else 55,.026)*ss(.12,.55,noise(Y,22)); pit=ss(.40,.62,noise(Y,620))*ss(-.1,.5,noise(Y,60)); col=mix(col,rgb(46,30,19),np.clip(k*.85+pit*.55,0,1))
            if c.name=='skull': f=fracture(X); s=sutures(X)*ss(-.5,.1,noise(X,30)+.35); col=mix(col,rgb(30,19,12),np.clip(f*.95+s*.7,0,1)); inner=np.linalg.norm((X-SKULL)/skull.SC-V(0,-.4,4.6),axis=1)<5.2; col=np.where(inner[:,None],col*.55,col)
            ro=.68+.20*grime+.08*g-.16*ridge+.08*noise(Y,200)
        else:
            r=ss(.0,1.,cav); col=mix(rgb(92,66,38),rgb(196,178,132),r*(.55+.45*ss(-.4,.4,b))); col=mix(col,rgb(58,38,22),ss(.25,.6,fbm(_along(Y,V(0,0,1),.2),260,3))*.6); ro=.34+.25*(1-r)
    elif m=='sinew':
        a=fbm(_along(Y,c.axis,.12),320,3); col=mix(rgb(86,38,24),rgb(140,78,46),ss(-.3,.5,a)); col=mix(col,rgb(38,17,12),np.clip(grime+.2,0,1)*.7); col=mix(col,rgb(170,116,74),ridge*.4); ro=.46+.2*noise(Y,150)
    elif m in('iron','steel'):
        r0=fbm(Y,34,4); r=ss(-.25,.30,r0+.45*(1-ao)+.35*dirt-.35*ridge-(.42 if m=='steel' else .04)); base=mix(rgb(96,92,88),rgb(62,60,60),ss(-.4,.4,fbm(Y,80,3))) if m=='iron' else mix(rgb(150,150,148),rgb(104,104,104),ss(-.4,.4,fbm(Y,60,3)))
        rc=mix(rgb(112,56,26),rgb(66,34,20),ss(-.3,.4,fbm(Y+3,110,3))); rc=mix(rc,rgb(146,84,44),ss(.2,.7,fbm(Y+8,95,4))*.45); edge=ridge*ss(-.3,.3,noise(Y,90)); base=mix(base,rgb(188,184,176),edge*.75); r=r*(1-edge*.7); col=mix(base,rc,r); col=mix(col,rgb(24,17,13),np.clip(dirt*1.2+hollow*.4-.25,0,1)*.8); me=np.clip(1-r*1.05,0,1)*(1-np.clip(dirt,0,1)*.6); ro=.42+.42*r+.10*noise(Y,160)-.12*edge
        if m=='steel': scr=np.abs(noise(X@np.stack([V(0,0,1),nrm(V(1,.4,0)),V(0,1,0)],1)*np.array([22,1700,1700]),1.)); col=mix(col,rgb(210,208,200),ss(.0,.04,.05-scr)*.25*(1-r)); ro=ro-.06*(1-r)
    elif m=='leather':
        a=fbm(Y,40,4); col=mix(rgb(98,60,36),rgb(62,38,25),ss(-.4,.4,a)); col=mix(col,rgb(142,98,62),np.clip(ridge*.8+ss(.25,.6,fbm(Y,120,3))*.35,0,1)); col=mix(col,rgb(26,16,11),np.clip(cracks(Y,150,.09)*.35+grime*.70,0,1)); ro=.62+.18*grime-.10*ridge
    elif m=='rag': a=fbm(Y,24,4); col=mix(rgb(142,124,94),rgb(98,80,56),ss(-.4,.4,a)); col=mix(col,rgb(70,30,20),ss(.28,.6,fbm(Y+2,30,3))*.55); col=mix(col,rgb(44,32,22),np.clip(grime*1.1,0,1)*.75); col=mix(col,rgb(172,156,124),ridge*.4); ro=np.full(n,.92)
    elif m=='cloth': col=clothcol(Y,grime,ridge); ro=np.full(n,.93)
    elif m=='wood': a=fbm(_along(Y,c.axis,.05),700,3); col=mix(rgb(104,74,46),rgb(62,42,26),ss(-.4,.4,a)); col=mix(col,rgb(30,20,14),grime*.6); ro=np.full(n,.8)
    else: col=np.tile(rgb(190,255,226),(n,1)); em=np.tile(np.array([.16,1.,.66]),(n,1)); ro=np.full(n,.4)
    if c.eyes is not None and m=='bone':
        for e in c.eyes: v=e-X; d=np.linalg.norm(v,axis=1); f=np.clip((N*v).sum(1)/(d+1e-9)*.8+.2,0,1); em+=GLOW*(f*np.exp(-np.maximum(d-.0066,0)/.0100)*.85)[:,None]
    return np.clip(col,0,1),np.clip(ro,.18,1),me,np.clip(em,0,1)
def clothcol(Y,grime,ridge):
    a=fbm(Y,14,4); col=mix(rgb(82,56,104),rgb(56,40,74),ss(-.4,.4,a)); col=mix(col,rgb(112,92,122),np.clip(ridge*.7+ss(.2,.6,fbm(Y,50,3))*.4,0,1)); return mix(col,rgb(40,30,28),np.clip(grime,0,1)*.75)
