"""Four legged rig, gaits and actions"""
from anim import *
QB=['root','pelvis','spine1','spine2','chest','neck1','neck2','head','jaw','scap_l','hum_l','rad_l','can_l','hoof_l','scap_r','hum_r','rad_r','can_r','hoof_r','fem_l','tib_l','met_l','hhoof_l','fem_r','tib_r','met_r','hhoof_r','tail1','tail2','tail3','saddle','mane']
QX={b:i for i,b in enumerate(QB)}
QP=[-1,0,1,2,3,4,5,6,7,4,9,10,11,12,4,14,15,16,17,1,19,20,21,1,23,24,25,1,27,28,3,6]
QM=np.array([QX[b[:-2]+('_r' if b.endswith('_l') else '_l')] if b[-2:] in('_l','_r') else QX[b] for b in QB])
def horse_joints(s=1.,leg=1.,neck=1.,wid=1.,headd=(0,-.40,-.36),nk=((0,-.62,1.48),(0,-.86,1.80),(0,-1.02,2.08))):
    """horse proportions; leg scales everything under the body, returns joint dict"""
    J={}; B=1.0
    def P(x,y,z): 
        zz=z*leg if z<=B else B*leg+(z-B)
        return V(x*wid,y,zz)*s
    J.update(root=V(0,0,0),pelvis=P(0,.55,1.36),spine1=P(0,.22,1.42),spine2=P(0,-.12,1.42),chest=P(0,-.42,1.38)); n1,n2,h=[np.array(q,float) for q in nk]; n2=n1+(n2-n1)*neck; h=n2+(h-np.array(nk[1],float))*neck
    J.update(neck1=P(*n1),neck2=P(*n2),head=P(*h)); J['headtip']=J['head']+V(*headd)*s; J['jaw']=J['head']+V(0,headd[1]*.10-.0,-.10)*s
    for l,m in(('_l',1),('_r',-1)):
        J['scap'+l]=P(m*.09,-.40,1.56); J['hum'+l]=P(m*.17,-.66,1.12); J['rad'+l]=P(m*.17,-.42,.98); J['can'+l]=P(m*.155,-.45,.54); J['hoof'+l]=P(m*.155,-.47,.17); J['hooft'+l]=P(m*.155,-.55,.0)
        J['fem'+l]=P(m*.13,.62,1.30); J['tib'+l]=P(m*.19,.36,.98); J['met'+l]=P(m*.165,.80,.62); J['hhoof'+l]=P(m*.165,.74,.18); J['hhooft'+l]=P(m*.165,.66,.0)
    J['tail1']=P(0,.86,1.44); J['tail2']=P(0,1.0,1.24); J['tail3']=P(0,1.04,.86); J['tailt']=P(0,1.02,.44); J['saddle']=P(0,-.10,1.60); J['mane']=J['neck2']+V(0,.05,.10)*s
    return J
class QRig:
    def __init__(s,name,J):
        s.name=name; s.J=J; s.head_pos=np.array([J[b] for b in QB]); s.mirror=QM; t={'pelvis':J['tail1'],'spine1':J['pelvis'],'spine2':J['spine1'],'chest':J['spine2'],'neck1':J['neck2'],'neck2':J['head'],'head':J['headtip'],'jaw':J['headtip']-V(0,0,.05),'tail1':J['tail2'],'tail2':J['tail3'],'tail3':J['tailt'],'saddle':J['saddle']+V(0,0,.1),'mane':J['mane']+V(0,0,.1),'root':V(0,0,.1)}
        for l in('_l','_r'): t.update({'scap'+l:J['hum'+l],'hum'+l:J['rad'+l],'rad'+l:J['can'+l],'can'+l:J['hoof'+l],'hoof'+l:J['hooft'+l],'fem'+l:J['tib'+l],'tib'+l:J['met'+l],'met'+l:J['hhoof'+l],'hhoof'+l:J['hhooft'+l]})
        s.tails=t
    def weights(s,spec,p):
        n=len(p); R=np.zeros((n,32)); J=s.J
        if callable(spec): d=spec(p)
        elif isinstance(spec,str): d={spec:1.}
        elif spec[0]=='mix': d=spec[1]
        else:
            d={}; k=spec[2] if len(spec)>2 else 7; bs=spec[1]
            for b in bs:
                q,_=seg(p,J[b],s.tails[b]); body=b in('pelvis','spine1','spine2','chest'); q=np.maximum(q-(.17*s.J['spine1'][2]/1.42 if body else .05 if b.startswith(('scap','hum','fem')) else 0.),0); d[b]=1/(q+.02)**k
                if b.endswith('_l'): d[b]=d[b]*(p[:,0]>-.01)
                if b.endswith('_r'): d[b]=d[b]*(p[:,0]<.01)
        for b,w in d.items(): R[:,QX[b]]+=w
        i=np.argsort(-R,1)[:,:4]; w=np.take_along_axis(R,i,1); w/=w.sum(1,keepdims=True)+1e-12; return i.astype(np.uint8),w
ALLQ=[b for b in QB if b not in('root','saddle','mane','jaw')]
QBASE=dict(b=(0,0,0),br=(0,0,0),sp=(0,0),nk=(0,0),hd=(0,0),jw=0.,tl=(0,0),**{k:(0,0,0,0) for k in('fl','fr','hl','hr')})
# b: body offset (right,forward,up); br: yaw,pitch(nose down +),roll; sp: spine pitch flex, yaw; nk: neck pitch (down +), yaw; hd: head pitch, yaw; tl: tail lift, sway
# feet: (forward, up, fold of the cannon backwards in deg, side)
class QSolver(Solver):
    def __init__(s,rig): s.r=rig; s.J=J=rig.J; s.H=J['fem_l'][2]; s.pos=rig.head_pos; s.off=np.array([s.pos[i]-(s.pos[QP[i]] if QP[i]>=0 else 0) for i in range(32)])
    def solve(s,p,style=None):
        J=s.J; W=[None]*32; Pw=np.zeros((32,3)); H=s.H; tr=s.off.copy()
        def put(b,R,pos=None): i=QX[b]; W[i]=R; Pw[i]=(Pw[QP[i]]+W[QP[i]]@s.off[i]) if pos is None else pos
        W[0]=np.eye(3); y,pt,ro=p['br']; Rb=eul(y,pt,ro); piv=J['spine1']; b0=piv+Bv(p['b'])*H; put('pelvis',Rb@Rx(-np.radians(p['sp'][0])*-1),b0+Rb@(J['pelvis']-piv)); R=W[1]
        for b in('spine1','spine2','chest'): R=R@eul(p['sp'][1]/3,-p['sp'][0]*2/3*-1*-1,0); put(b,R)
        Rn=W[QX['chest']]; put('neck1',Rn@eul(p['nk'][1]*.5,p['nk'][0]*.55,0)); put('neck2',W[QX['neck1']]@eul(p['nk'][1]*.5,p['nk'][0]*.45,0)); put('head',W[QX['neck2']]@eul(p['hd'][1],p['hd'][0],0)); put('jaw',W[QX['head']]@Rx(np.radians(p['jw'][0]*24))); put('mane',W[QX['neck2']]); put('saddle',W[QX['spine2']])
        lf,sw=p['tl']
        for i,b in enumerate(('tail1','tail2','tail3')): put(b,W[QX['pelvis' if i==0 else f'tail{i}']]@Rz(np.radians(sw*(.5+.4*i)))@Rx(np.radians(lf*(.6 if i==0 else .35))))
        for k,l,fr in(('fl','_l',1),('fr','_r',1),('hl','_l',0),('hr','_r',0)):
            f,u,fold,sd=p[k]; m=1 if l=='_l' else -1
            if fr:
                put('scap'+l,W[QX['chest']]); up,lo,ca,ho,tip='hum'+l,'rad'+l,'can'+l,'hoof'+l,J['hooft'+l]; hint=V(0,1,.15)
            else: up,lo,ca,ho,tip='fem'+l,'tib'+l,'met'+l,'hhoof'+l,J['hhooft'+l]; hint=V(0,-1,.2)
            Hh=Pw[QX['scap'+l]]+W[QX['scap'+l]]@(J[up]-J['scap'+l]) if fr else Pw[1]+W[1]@(J[up]-J['pelvis'])
            hf=J[ho]+V(m*0-sd*H,-f*H,u*H); cv=J[ca]-J[ho]; ln=np.linalg.norm(cv); ang=np.arctan2(cv[1],cv[2]); base=-f*(.55 if fr else .75); d=Rx(np.radians(fold)*(1 if fr else 1))@Rx(-base)@cv    # fold tips the knee end forward so the hoof trails
            d=Rx(np.radians(fold))@Rx(f*.55 if fr else f*.60)@cv
            K=hf+d; a,b_=np.linalg.norm(J[lo]-J[up]),np.linalg.norm(J[ca]-J[lo]); E,K2=s.ik(Hh,K,a,b_,hint); 
            if np.linalg.norm(K2-K)>1e-4: hf=K2+nz(hf-K2)*ln
            q1,q2,q3=nz(E-Hh),nz(K2-E),nz(hf-K2); side=V(1,0,0); r1,r2,r3=J[lo]-J[up],J[ca]-J[lo],J[ho]-J[ca]
            put(up,s.limb(r1,side,q1,side)); put(lo,s.limb(r2,side,q2,side)); put(ca,s.limb(r3,side,q3,side)); pa=np.radians(np.clip(fold*.75-max(0,-f)*60*(1 if u<.03 else 1),-60,100)); put(ho,Rx(pa)@np.eye(3) if u<.02 and fold<8 else W[QX[ca]]@Rx(np.radians(np.clip(fold*.35,-20,50))))
        loc=np.zeros((32,3,3)); t=np.zeros((32,3))
        for i in range(32):
            pa=QP[i]; loc[i]=W[i] if pa<0 else W[pa].T@W[i]; t[i]=Pw[i] if pa<0 else W[pa].T@(Pw[i]-Pw[pa])
        return loc,t,None,W,Pw
def qbake(sv,keys,dur,loop=False,marks=None,base=None):
    n=max(int(round(dur*FPS)),1)+1; T=np.linspace(0,dur,n); tr={}
    import anim; old=anim.BASE; anim.BASE=QBASE
    try: tr=track(keys,base or {},n,dur,loop)
    finally: anim.BASE=old
    Q=np.zeros((n,32,4)); TT=np.zeros((n,5,4)); TT[...,3]=1
    for i in range(n):
        loc,t,_,W,Pw=sv.solve({k:v[i] for k,v in tr.items()})
        for b in range(32): Q[i,b]=quat(loc[b])
        TT[i,0,:3]=t[1]
    if loop: Q[-1]=Q[0]; TT[-1]=TT[0]
    for i in range(1,n): s_=(Q[i]*Q[i-1]).sum(-1)<0; Q[i][s_]*=-1
    return dict(q=Q,t=TT,dur=dur,loop=loop,marks=marks or {})
def gait(ph,stride,T,duty,lift,fold,bob=(0,0),pitch=(0,0),flex=(0,0),neck=(0,0),N=16,base={},hstride=None,tail=0.,roll=0.):
    K=[]
    for i in range(N):
        t=i/N; d={}
        for k in('fl','fr','hl','hr'):
            p=(t+ph[k])%1; st_=stride if k[0]=='f' else (hstride or stride); c=.04 if k[0]=='f' else -.02
            if p<duty: q=p/duty; f,u,fo=(.5-q)*st_+c,0.,np.interp(q,[0,.8,1],[0,0,10])
            else: q=(p-duty)/(1-duty); f=(-.5+.5-.5*np.cos(q*np.pi))*st_+c; u=lift*np.sin(q*np.pi)**1.1*(1 if k[0]=='f' else .75); fo=fold*(np.sin(q**.75*np.pi)**1.2)*(1. if k[0]=='f' else .8)
            d[k]=(f,u,fo,0)
        q=2*np.pi*t; d.update(b=(0,0,bob[0]*np.sin(q*(2 if bob[1]>=10 else 1)+bob[1]%10)),br=(0,pitch[0]*np.sin(q+pitch[1]),roll*np.sin(q)),sp=(flex[0]*np.sin(q+flex[1]),0),nk=(base.get('nk',(0,0))[0]+neck[0]*np.sin(q*(2 if bob[1]>=10 else 1)+neck[1]),0),tl=(tail,6*np.sin(q))); K.append((t*T,d))
    return K
def qclips(kind,J):
    sv=QSolver(QRig(kind,J)); H=sv.H; f=np.sqrt(H/1.3); C={}; hoof=kind in('horse','stag','skhorse'); low=dict(wolf=(26,0),boar=(10,0)).get(kind,(0,0)); B=dict(nk=low)
    def g(n,ph,stride,T,duty,lift,fold,**k): T=T*f; C[n]=qbake(sv,gait(ph,stride,T,duty,lift,fold,base=B,**k),T,True,dict(v=stride*H/(duty*T)),B)
    I=[]
    for t in np.linspace(0,1,9)[:-1]: q=2*np.pi*t; I.append((t*4,dict(b=(.01*np.sin(q),0,-.006+.006*np.cos(2*q)),nk=(low[0]+3*np.sin(q)+ (3 if t>.5 else 0),7*np.sin(q)),hd=(2*np.sin(2*q),5*np.sin(q+.6)),tl=(4,16*np.sin(3*q)),hl=(-.03,0,0,0) if 1 else 0)))
    C['idle']=qbake(sv,I,4.,True,{},B)
    g('walk',dict(hl=0.,fl=.75,hr=.5,fr=.25),.46,1.10,.64,.075,46,bob=(.010,11.),neck=(4,1.),roll=1.5,tail=6)
    g('trot',dict(hl=0.,fr=0.,hr=.5,fl=.5),.72,.62,.45,.14,70,bob=(.030,10.5),neck=(2,0.),tail=14)
    if hoof: g('gallop',dict(hr=0.,hl=.90,fr=.60,fl=.48),1.35,.52,.28,.22,95,bob=(.045,2.4),pitch=(5,1.0),flex=(7,.4),neck=(9,2.6),tail=34)
    else: g('gallop',dict(hr=0.,hl=.93,fr=.52,fl=.45),1.45,.46,.26,.20,85,bob=(.05,2.4),pitch=(8,1.0),flex=(15,.4),neck=(10,2.6),tail=26)
    g('back',dict(hl=0.,fr=0.1,hr=.5,fl=.6),-.36,1.0,.62,.06,36,bob=(.008,11.),neck=(3,0.))
    nk0=low[0]; r=lambda *k:qbake(sv,[(a,b) for a,b in k],k[-1][0],False,{},B)
    if hoof: C['rear']=r((0,{}),(.22,dict(br=(0,8,0),b=(0,-.05,-.06),nk=(20,0),hl=(.12,0,0,0),hr=(.10,0,0,0))),(.62,dict(br=(0,-46,0),b=(0,-.30,.26),nk=(24,0),hd=(14,0),fl=(.10,.62,95,0),fr=(.22,.50,80,0),hl=(.10,0,0,0),hr=(.16,0,0,0),jw=.8,tl=(20,0))),(.95,dict(br=(0,-48,3),b=(0,-.30,.27),nk=(16,8),fl=(.24,.52,70,0),fr=(.10,.64,95,0),hl=(.10,0,0,0),hr=(.16,0,0,0),jw=1.)),(1.30,dict(br=(0,-6,0),b=(0,-.04,.02),nk=(0,0),fl=(.16,.05,20,0),fr=(.10,.08,30,0),hl=(.06,0,0,0),hr=(.10,0,0,0),jw=.3)),(1.42,dict(br=(0,5,0),b=(0,0,-.05),nk=(14,0),fl=(.12,0,0,0),fr=(.06,0,0,0))),(1.8,dict(br=(0,0,0),b=(0,0,0),nk=(0,0),hd=(0,0),fl=(0,0,0,0),fr=(0,0,0,0),hl=(0,0,0,0),hr=(0,0,0,0),jw=0.)))
    else: C['rear']=r((0,{}),(.20,dict(b=(0,-.14,-.10),br=(0,4,0),nk=(nk0+8,0),jw=.3)),(.38,dict(b=(0,.22,.04),br=(0,-10,0),nk=(nk0-22,0),hd=(-14,0),jw=1.,fl=(.24,.12,30,0),fr=(.20,.10,40,0))),(.48,dict(b=(0,.26,.0),br=(0,4,0),nk=(nk0+6,0),hd=(8,0),jw=0.,fl=(.26,0,0,0),fr=(.22,0,0,0))),(.95,dict(b=(0,0,0),br=(0,0,0),nk=(nk0,0),hd=(0,0),fl=(0,0,0,0),fr=(0,0,0,0))))
    C['att']=C['rear'] if not hoof else r((0,{}),(.2,dict(nk=(-14,0),br=(0,-6,0))),(.38,dict(nk=(26,0),br=(0,5,0),b=(0,.06,-.03),jw=.7)),(.8,dict(nk=(0,0),br=(0,0,0),b=(0,0,0),jw=0.)))
    C['hit']=r((0,{}),(.10,dict(br=(4,6,5),b=(.03,-.03,-.05),nk=(nk0-14,14),hd=(-8,8),jw=.9)),(.5,dict(br=(0,0,0),b=(0,0,0),nk=(nk0,0),hd=(0,0),jw=0.)))
    C['jump']=r((0,{}),(.18,dict(br=(0,-14,0),b=(0,0,-.04),nk=(nk0+10,0),fl=(.10,.20,90,0),fr=(.14,.16,80,0),hl=(-.10,0,0,0),hr=(-.06,0,0,0))),(.42,dict(br=(0,-4,0),b=(0,0,.06),fl=(.20,.30,100,0),fr=(.22,.30,95,0),hl=(-.34,.18,40,0),hr=(-.30,.20,50,0),nk=(nk0+16,0))),(.62,dict(br=(0,10,0),b=(0,0,.02),fl=(.34,.04,0,0),fr=(.26,.02,0,0),hl=(-.10,.26,70,0),hr=(-.06,.26,70,0))),(.8,dict(br=(0,0,0),b=(0,0,0),fl=(0,0,0,0),fr=(0,0,0,0),hl=(0,0,0,0),hr=(0,0,0,0),nk=(nk0,0))))
    dead=dict(br=(0,2,86),b=(-.32,.05,-.74),nk=(8,0),hd=(4,0),fl=(.16,.42,14,-.42),fr=(.10,.12,20,-.50),hl=(.10,.40,10,-.42),hr=(-.04,.10,20,-.50))
    C['death']=r((0,{}),(.18,dict(nk=(nk0-18,10),hd=(-10,0),jw=1.,br=(0,-4,4),b=(0,-.03,-.05))),(.42,dict(br=(0,16,10),b=(-.02,.10,-.28),nk=(nk0+16,0),fl=(-.18,.0,60,0),fr=(-.14,.0,60,0),jw=.8)),(.80,dict(br=(0,8,58),b=(-.20,.12,-.60),nk=(nk0+4,0),fl=(.06,.22,50,-.24),fr=(.04,.08,50,-.34),hl=(.04,.20,20,-.20),hr=(.02,.05,20,-.30))),(1.0,{**dead,'nk':(-4,0)}),(1.12,{**dead,'b':(-.32,.05,-.725),'jw':.5}),(1.5,{**dead,'jw':.3}))
    return C
