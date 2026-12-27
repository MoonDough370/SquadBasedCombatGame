"""What the grave left on it: sinew, armour, leather, a broken arrow, the sword and the lights in the eyes. (name, Sculpt, weights, material)"""
from bones import *; import skull
from scipy.spatial.transform import Rotation as Ro
ALL=[]
def add(n,S,w,m): ALL.append((n,S,w,m))
O=SKULL
add('skull',skull.skull_field(O),{'head':1},'bone'); add('mandible',skull.mandible(O),{'jaw':1},'bone'); add('teeth_u',skull.upper_teeth(O),{'head':1},'tooth'); add('teeth_l',skull.lower_teeth(O),{'jaw':1},'tooth')
for q in PIECES: add(*q,'bone')
EYES=[O+V(m*2.55,-6.5,1.5)*skull.SC for m in(1,-1)]
S=Sculpt(.0001); [S.ell(e,.0066,.0001) for e in EYES]; add('eyes',S,{'head':1},'eye')
rng=np.random.default_rng(5)
# ---------------------------------------------------------------- sinew: discs, dried cord, torn ligament stubs
z=np.linspace(1.018,1.648,44); add('discs',Sculpt(.002).poly([(0,float(SY(q)),q) for q in z],[.0135,.0128,.0115,.0100,.0098,.0100],.002),lambda p:spinewv(p[:,2]),'sinew')
def spinewv(z):
    c=[1.0,1.075,1.185,1.33,1.52]; t=np.interp(z,c,range(5)); return {b:np.clip(1-np.abs(t-i),0,1) for i,b in enumerate(['pelvis','spine1','spine2','chest','neck'])}
def strands(name,A,B,n,r,w,spread=.006,sag=.004,fray=.3):
    """torn strips: some reach B, the others hang loose before it"""
    S=Sculpt(.0025); A,B=np.asarray(A),np.asarray(B)
    for i in range(n):
        a=A[i%len(A)]+rng.normal(0,spread*.5,3); b=B[i%len(B)]+rng.normal(0,spread*.5,3); e=1 if rng.random()>fray else rng.uniform(.45,.8); m=(a+b)/2+rng.normal(0,sag,3); P=curve([a,m,b],12)[:max(4,int(12*e))]; S.poly(P,[r*1.5,r*.7,r*(.9 if e==1 else .25)],.0025,n=nrm(rng.normal(size=3)),f=1.5)
    add(name,S,w,'sinew')
for l,m in SIDES:
    H,K,A=J['thigh_'+l],J['calf_'+l],J['foot_'+l]; k=lambda a,b,c:K+V(m*a,b,c); h=lambda a,b,c:H+V(m*a,b,c); q=lambda a,b,c:A+V(m*a,b,c); s=J['uparm_'+l]; x=lambda a,b,c:s+V(m*a,b,c)
    strands('knee_'+l,[k(.034,.004,.020),k(-.034,.004,.020),k(.012,.026,.012),k(-.012,.026,.012)],[k(.034,.012,-.045),k(-.028,.004,-.055),k(.012,.018,-.035),k(-.012,.018,-.035)],9,.0030,{'calf_'+l:1})
    strands('patl_'+l,[k(.003,-.040,.028),k(-.002,-.040,-.004)],[k(.003,-.030,.075),k(0,-.030,-.052)],5,.0036,{'calf_'+l:1},.004,.002,.2)
    strands('hip_'+l,[h(-.012,-.028,.026),h(-.002,-.012,.034),h(-.006,.030,.020)],[h(.046,-.004,-.030),h(.050,.006,.004),h(.040,.022,-.022)],7,.0032,{'thigh_'+l:1})
    strands('ankle_'+l,[q(.024,.002,.002),q(-.021,-.002,.006),q(0,.020,.022)],[q(.018,.028,-.045),q(-.012,.018,-.035),q(0,.046,-.052)],8,.0026,{'foot_'+l:1})
    strands('shoulder_'+l,[x(-.024,.006,.018),x(-.022,.018,.0),x(-.020,-.012,.014)],[x(.020,.004,.004),x(.016,.018,-.012),x(.018,-.014,-.004)],7,.0030,{'uparm_'+l:1})
    E,W=J['loarm_'+l],J['hand_'+l]; v=nrm(W-E); u=nrm(E-s); sd=nrm(np.cross(u,V(0,1,0)))
    strands('elbow_'+l,[E-u*.03+sd*.024,E-u*.03-sd*.024,E-u*.035+V(0,-.012,0)],[E+v*.035+sd*.014,E+v*.035-sd*.014,E+v*.045],8,.0026,{'loarm_'+l:1})
    w_,F=hframe(l); g=lambda a,b,c:w_+F@V(a,b,c); strands('wrist_'+l,[g(-.022,.008,.012),g(-.022,-.008,.0),g(-.020,.007,-.016)],[g(.036,.007,.016),g(.034,-.007,.0),g(.036,.006,-.018)],8,.0021,{'hand_'+l:1},.004,.002)
    strands('membrane_'+l,[E+(W-E)*t+F@V(0,0,.004) for t in(.35,.5,.62)],[E+(W-E)*(t+.08)-F@V(0,0,.014) for t in(.35,.5,.62)],6,.0022,{'loarm_'+l:1},.006,.002,.4)
    c=lambda a,b,d:O+V(m*a,b,d)*skull.SC; strands('masseter_'+l,[c(5.9,-5.4,-1.0),c(6.2,-4.2,-.8)],[c(5.1,-3.2,-5.2),c(5.2,-2.6,-4.6)],5,.0021,{'head':1},.005,.002,.55)
strands('nape',[(.012,.040,1.63),(-.012,.040,1.63),(0,.045,1.60)],[(.014,.062,1.49),(-.014,.062,1.49),(0,.072,1.50)],7,.0032,lambda p:spinewv(p[:,2]),.005,.004)
strands('sacro',[(.05,.088,1.03),(-.05,.088,1.03)],[(.026,.078,.975),(-.026,.078,.975)],6,.003,{'pelvis':1})
# ---------------------------------------------------------------- armour
IR=.0016
def shell(S,P,r=IR,rim=None,rk=.002):
    P=np.asarray(P,float); from scipy.ndimage import zoom; q=1 if P.shape[1]>60 else 2; P=zoom(P,((q*(P.shape[0]-1)+1)/P.shape[0],(q*(P.shape[1]-1)+1)/P.shape[1],1),order=3,mode='nearest',grid_mode=False) if P.shape[0]>3 else P; S.sheet(P,r,.001)
    if rim is not None:
        for e in rim: L={'t':P[0],'b':P[-1],'l':P[:,0],'r':P[:,-1]}[e]; S.poly(L,.0031,rk)
    return P
s=J['uparm_l']; ua=nrm(J['loarm_l']-s); S=Sculpt(.001); ax=nrm(V(.62,.02,.80)); X=nrm(np.cross(V(0,1,0),ax)); Y=np.cross(ax,X); c0=s+V(.004,.004,.004)
def dome(th,ph,R=.084): return c0+(ax*np.cos(th)+(X*np.cos(ph)+Y*np.sin(ph))*np.sin(th)*V(1,1.10,1))*R*(1+.05*np.cos(2*ph))
P=[[dome(t,p) for p in np.linspace(0,2*np.pi,33)] for t in np.linspace(.0,1.28,11)]; shell(S,P,IR,'b')
S.poly([dome(t,np.pi,.0875) for t in np.linspace(0,1.25,9)]+[],.0036,.004); S.poly([dome(t,0,.0875) for t in np.linspace(0,1.25,9)],.0036,.004)
for t in(.62,): S.poly([dome(t,p,.0848) for p in np.linspace(0,2*np.pi,33)],.0018,.003)
for p in np.arange(8)*np.pi/4+.39: S.ell(dome(1.13,p,.0865),.0042,.0008)
for a,r in((0.,1.),): S.rc(c0+ax*.082,c0+ax*.094,.0125,.0085,.004); S.rc(c0+ax*.094,c0+ax*.135,.0082,.0008,.003)            # spike on the crown
add('pauldron',S,{'clav_l':1},'iron')
fr=nrm(np.cross(ua,V(0,0,1))); up=np.cross(fr,ua); up=up if up[2]>0 else -up; fr=fr if fr[1]<0 else -fr
for k,(a,b,r0,r1) in enumerate(((.045,.092,.078,.074),(.080,.128,.071,.066))):
    S=Sculpt(.001); P=[[s+ua*(a+(b-a)*t)+(up*np.cos(p)+fr*np.sin(p))*(r0+(r1-r0)*t+.004*np.sin(t*3.1)) for p in np.linspace(-1.75,1.75,21)] for t in np.linspace(0,1,5)]; shell(S,P,IR,'blr')
    for p in(-1.5,-.5,.5,1.5): S.ell(s+ua*(a+(b-a)*.25)+(up*np.cos(p)+fr*np.sin(p))*(r0+.0025),.0040,.0008)
    S.group(.001,SUB); 
    if k==1: S.ell(s+ua*.130+(up*np.cos(.7)+fr*np.sin(.7))*.066,(.016,.013,.016),.002); S.ell(s+ua*.127+(up*np.cos(-1.1)+fr*np.sin(-1.1))*.066,(.010,.012,.012),.002)
    add('lame%d'%k,S,{'uparm_l':1},'iron')
# bracer, right forearm
E,W=J['loarm_r'],J['hand_r']; v=nrm(W-E); w_,F=hframe('r'); d,n,t=F.T; L=np.linalg.norm(W-E); n2=nrm(n-v*(n@v)); t2=np.cross(v,n2); S=Sculpt(.001)
R=lambda q:np.interp(q,[0,.25,.7,1],[.046,.043,.036,.039]); cen=lambda q:E+(W-E)*(.24+.62*q)
P=[[cen(q)+(n2*np.cos(p)*.92+t2*np.sin(p)*1.12)*R(q) for p in np.linspace(-2.45,2.45,27)] for q in np.linspace(0,1,11)]; shell(S,P,IR,'tblr'); S.poly([cen(q)+n2*(R(q)*.92+.0016) for q in np.linspace(.02,.98,11)],[.0052,.0040,.0045],.004)
for q in(.12,.88):
    for p in(-1.9,-1.1,1.1,1.9): S.ell(cen(q)+(n2*np.cos(p)*.92+t2*np.sin(p)*1.12)*(R(q)+.001),.0036,.0006)
S.group(.0015,SUB); q,p=.45,1.35; S.box(cen(q)+(n2*np.cos(p)+t2*np.sin(p)*1.12)*R(q),(.0022,.020,.026),.0005,np.stack([v,t2,n2],1)@rot(rz=24)); add('bracer',S,{'loarm_r':1},'iron')
S=Sculpt(.001)
for q in(.24,.72): P=[[cen(q+dq)+(n2*np.cos(p)*.92+t2*np.sin(p)*1.12)*(R(q)+.0036) for p in np.linspace(-np.pi,np.pi,29)] for dq in(-.045,0,.045)]; shell(S,P,.0016)
add('bracer_straps',S,{'loarm_r':1},'leather')
# greave, right shin
K,A=J['calf_r'],J['foot_r']; v=nrm(A-K); f=nrm(V(-.18,-1,0)-v*(V(-.18,-1,0)@v)); sd=np.cross(v,f); cen=lambda q:K+(A-K)*(.13+.72*q)+V(-.007,-.002,0); R=lambda q:np.interp(q,[0,.12,.35,.8,1],[.047,.044,.046,.036,.041]); S=Sculpt(.001)
P=[[cen(q)+(f*np.cos(p)*(1.02+.16*np.exp(-(p/.22)**2))+sd*np.sin(p)*1.06)*R(q)-v*.022*np.exp(-(p/.5)**2)*(q<.05) for p in np.linspace(-1.85,1.85,29)] for q in np.linspace(0,1,13)]; shell(S,P,IR,'tblr')
S.poly([cen(q)+(f*np.cos(p)*1.02+sd*np.sin(p)*1.06)*(R(q)+.001) for q,p in zip(np.full(17,.13),np.linspace(-1.8,1.8,17))],.0022,.003)
S.group(.0015,SUB); S.ell(cen(.99)+(f*np.cos(.9)+sd*np.sin(.9))*R(1),(.014,.018,.022),.002); S.box(cen(.55)+(f*np.cos(-.9)+sd*np.sin(-.9))*R(.55),(.0020,.03,.024),.0005,rot(ry=62,rz=20)); add('greave',S,{'calf_r':1},'iron')
S=Sculpt(.001)
for q in(.26,.74): P=[[cen(q+dq)+(f*np.cos(p)*1.02+sd*np.sin(p)*1.06)*(R(q)+(.0036 if abs(p)<1.9 else .001)) for p in np.linspace(-np.pi,np.pi,29)] for dq in(-.032,0,.032)]; shell(S,P,.0016)
add('greave_straps',S,{'calf_r':1},'leather')
# rag wraps, left shin and left forearm
def wraps(name,A,B,r,turns,w,off=V(0,0,0),wd=.017,tilt=.35,el=1.2,sx=V(1,0,0)):
    v=nrm(B-A); a=nrm(sx-v*(sx@v)); b=np.cross(v,a); S=Sculpt(.0015); N=int(turns*22); P=[]
    for i in range(N+1):
        u=i/N; p=u*turns*2*np.pi; c=A+(B-A)*u+off; q=c+(a*np.cos(p)*el+b*np.sin(p))*(np.interp(u,np.linspace(0,1,len(r)),r)+.0016*np.sin(p*2.3+u*9)); g=nrm(v+(a*np.cos(p+1)+b*np.sin(p+1))*tilt); P.append([q-g*wd*.5-(q-c)*.05,q+(q-c)*.03,q+g*wd*.5+(q-c)*.05])
    shell(S,P,.0015); e=P[-1][1]; S.sheet([[e+V(x,.002*np.sin(k),-k*.013)+(q_-e)*0 for x in(-.008,0,.007)] for k,q_ in zip(range(6),[e]*6)],[[.0012]*3]*5+[[.0004]*3],.001); add(name,S,w,'rag')
K,A=J['calf_l'],J['foot_l']; wraps('shinwrap',K+(A-K)*.34,K+(A-K)*.86,[.034,.031,.027,.030],7.5,{'calf_l':1},V(.008,.002,0),wd=.033,tilt=.16); E,W=J['loarm_l'],J['hand_l']; wraps('armwrap',E+(W-E)*.50,E+(W-E)*.97,[.026,.025,.026],6,{'loarm_l':1},wd=.027,tilt=.14,sx=hframe('l')[1][:,2])
# ---------------------------------------------------------------- leather: baldric and belt
def band(S,C,wd,th,upv,k=.001):
    C=np.asarray(C); T=np.gradient(C,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True); rows=[]
    for c,t,o in zip(C,T,upv): s_=nrm(np.cross(o,t)); rows.append([c+s_*wd*q+o*(.0012*(1-q*q)) for q in(-1,0,1)])
    S.sheet(rows,th,k); return rows
C=curve([(.112,.010,1.512),(.096,-.052,1.492),(.055,-.104,1.415),(-.012,-.128,1.335),(-.075,-.118,1.262),(-.128,-.062,1.190),(-.146,.005,1.170),(-.120,.078,1.205),(-.055,.118,1.290),(.020,.126,1.375),(.078,.122,1.455),(.108,.070,1.508),(.112,.010,1.512)],64)
nout=np.array([nrm([p[0]*.9,(p[1]-.01)*1.3,max(0,p[2]-1.44)*1.6]) for p in C]); C=C+nout*.004; S=Sculpt(.001); band(S,C,.019,.0021,nout)
def chestw(p): f=np.clip((p[:,2]-1.17)/.10,0,1); return {'chest':f,'spine2':1-f}
add('baldric',S,chestw,'leather'); i=19; T=nrm(C[i+1]-C[i-1]); o=nout[i]; sd=nrm(np.cross(o,T)); S=Sculpt(.001); c=C[i]+o*.004
S.poly([c+T*a+sd*b for a,b in((-.018,-.025),(.018,-.025),(.018,.025),(-.018,.025),(-.018,-.025))],.0032,.001); S.rc(c-sd*.024+o*.001,c+sd*.024+o*.001,.0026,.0026,.001); S.rc(c+o*.002,c+T*.020+o*.004,.0022,.0016,.001)
for j in(4,9,14,26,31,36,41,46,51): S.ell(C[j]+nout[j]*.0035,.0046,.0005)
add('baldric_iron',S,chestw,'iron')
a=np.linspace(0,2*np.pi,65); C=np.array([(.158*np.sin(q),.012-.104*np.cos(q)*(1 if np.cos(q)>0 else 1.02),1.024-.012*np.cos(q)+.012*np.sin(q)) for q in a]); nout=np.array([nrm([np.sin(q)/.158,-np.cos(q)/.104,0]) for q in a]); S=Sculpt(.001); band(S,C,.0215,.0025,nout); band(S,C+nout*.002+V(0,0,.0),.0040,.0026,nout)
e=C[4]+nout[4]*.005; S.sheet([[e+V(x+.002*k,-.002-.0008*k*k,-.006-.017*k) for x in(-.014,0,.014)] for k in range(10)],[[.0019]*3]*9+[[.0012]*3],.001); add('belt',S,{'pelvis':1},'leather')
S=Sculpt(.001); c=C[0]+V(0,-.0055,0); S.poly([c+V(x,0,z) for x,z in((-.024,-.029),(.024,-.029),(.027,0),(.024,.029),(-.024,.029),(-.027,0),(-.024,-.029))],.0042,.002); S.rc(c+V(-.024,-.002,0),c+V(.026,-.006,.001),.0028,.0022,.001)
for j in range(6,60,6): S.ell(C[j]+nout[j]*.004,(.0062,.0062,.0062),.0005)
S.poly([C[52]+nout[52]*.007+V(.011*np.sin(q),0,-.028+.013*np.cos(q)) for q in np.linspace(0,2*np.pi,17)],.0028,.0005); add('belt_iron',S,{'pelvis':1},'iron')
# ---------------------------------------------------------------- cowl: twisted rolls of old cloth round the neck
S=Sculpt(.006); N=73
for k,(rx,ry,z0,r,ph) in enumerate(((.088,.082,1.496,.0185,0.),(.074,.070,1.516,.0165,1.7),(.098,.090,1.480,.0130,3.1),(.080,.074,1.504,.0150,4.4))):
    q=np.linspace(0,2*np.pi,N); Q=np.array([(rx*np.sin(a),.016-ry*np.cos(a)+.004*np.sin(3*a+ph),z0-.030*max(0,np.cos(a))**1.5-.010*np.cos(a)+.007*np.sin(2*a+ph)+.004*np.sin(5*a+ph*2)) for a in q]); nn=np.array([nrm([np.sin(a),-np.cos(a),.9*np.sin(a*2.5+ph)]) for a in q]); S.poly(Q,r*(1+.18*np.sin(q*3+ph)),.004,n=nn,f=1.75)
def cowl(p): f=np.clip((p[:,2]-1.50)/.05,0,1)*.35; return {'chest':1-f,'neck':f}
add('cowl',S,cowl,'cloth')
# ---------------------------------------------------------------- broken arrow in the chest
a0=V(-.040,-.02,1.335); dr=nrm(V(-.42,-.86,.26)); tip=a0+dr*.30; S=Sculpt(.0004); S.rc(a0-dr*.06,tip,.0042,.0040,.0005); add('arrow',S,{'chest':1},'wood'); S=Sculpt(.0004); sx=nrm(np.cross(dr,V(0,0,1))); sy=np.cross(sx,dr)
for q in(0,2.09,4.19): u=sx*np.cos(q)+sy*np.sin(q); S.sheet([[tip-dr*(.080-.070*t)+u*.0035,tip-dr*(.086-.070*t)+u*(.0035+.014*np.sin(np.clip(t*1.15+.12,0,1)*np.pi)**.6)] for t in np.linspace(0,1,9)],.0007,.0005)
S.poly([tip-dr*.090+(sx*np.cos(q)+sy*np.sin(q))*.0036 for q in np.linspace(0,2*np.pi,9)],.0014,.0005); add('fletching',S,{'chest':1},'rag')
# ---------------------------------------------------------------- sword: +z along the blade, -y to the cutting edge, origin in the fist
SWORD=[]
w_,F=hframe('r'); d,n,t=F.T; SR=np.stack([np.cross(-d,t),-d,t],1); SO=J['wpn_r']
def sw(n,S,m): SWORD.append((n,S,{'wpn_r':1},m))
S=Sculpt(.0004).at(SO,SR); z=np.array([.085,.12,.30,.50,.70,.82,.885,.925,.948]); w=np.array([.0250,.0245,.0228,.0212,.0190,.0168,.0130,.0070,.0008]); zz=np.linspace(.085,.948,40); ww=np.interp(zz,z,w); wob=.0012*np.sin(zz*23)
S.sheet([[(0,q*x+o,y) for q in(-1,-.72,0,.72,1)] for y,x,o in zip(zz,ww,wob)],np.array([[.0004,.0021,.0036,.0021,.0004]])*np.interp(zz,[.085,.8,.948],[1.,.8,.35])[:,None],.0006)
S.group(.0012,SUB)
for m in(1,-1): S.rc((m*.0052,0,.10),(m*.0044,0,.60),.0030,.0022,.001)
S.group(.0006,SUB)
for y,z,ry,rz,a in((-1,.24,.005,.008,20),(-1,.42,.0085,.011,-15),(-1,.445,.004,.005,0),(-1,.61,.006,.012,30),(-1,.77,.0045,.006,0),(1,.33,.0055,.008,-20),(1,.545,.009,.010,10),(1,.70,.004,.009,25),(1,.855,.006,.007,0)): S.box((0,y*(np.interp(z,zz,ww)+.0012),z),(.02,ry,rz),.0005,rot(rx=45+a))
sw('blade',S,'steel')
S=Sculpt(.0015).at(SO,SR); S.poly(curve([(0,-.098,.093),(0,-.060,.078),(0,-.022,.074),(0,.022,.074),(0,.060,.078),(0,.098,.093)],15),[.0068,.0062,.0085,.0100,.0085,.0062,.0068],.002,n=(1,0,0),f=1.15)
for m in(1,-1): S.ell((0,m*.100,.095),(.0095,.0105,.0105),.003)
S.box((0,0,.076),(.0125,.0260,.0125),.003); S.ell((0,0,-.112),(.0155,.0245,.0245),.002); S.ell((0,0,-.112),(.0195,.0130,.0130),.003); S.rc((0,0,-.13),(0,0,-.140),.0065,.0045,.002); S.rc((0,0,-.092),(0,0,-.080),.0115,.0130,.002); sw('hilt',S,'iron')
S=Sculpt(.0010).at(SO,SR); S.rc((0,0,-.088),(0,0,.062),.0125,.0135,.001); q=np.linspace(0,1,120); S.poly([(.0122*np.cos(a*2*np.pi*15),.0142*np.sin(a*2*np.pi*15),-.084+.142*a) for a in q],.0040,.0012); sw('grip',S,'leather')
