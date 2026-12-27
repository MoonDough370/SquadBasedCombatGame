"""Procedural PBR materials. m(ctx)->dict(col sRGB n x 3, rough, metal, h metres, tint, grime, emis). ctx.P object space; plates also have mu,mv (metres along), U,W (0..1), d (distance to trimmed edge), s."""
import numpy as np
from sdf import fbm, noise, V
def ss(x,a,b): t=np.clip((np.asarray(x,float)-a)/(b-a),0,1); return t*t*(3-2*t)
C=lambda *a:np.array(a,float)
def hexc(h): h=h.lstrip('#'); return C(*[int(h[i:i+2],16)/255 for i in(0,2,4)])
def mix(a,b,k):
    k=np.asarray(k,float); o={}
    for q in set(a)|set(b):
        x,y=a.get(q,0),b.get(q,0); o[q]=(np.asarray(x)*(1-k[:,None])+np.asarray(y)*k[:,None]) if q=='col' else np.asarray(x)*(1-k)+np.asarray(y)*k
    return o
def blend(m1,m2,mask):
    """mask(ctx)->0..1"""
    return lambda c:mix(m1(c),m2(c),mask(c))
def ax(c,scale):
    """stretched noise coordinates"""
    return np.ascontiguousarray(c.P*np.asarray(scale,float)+c.seed*.37)
def off(c): return c.P+c.seed*.731
def cavity(c,a=.0): return ss(-c.curv,a,.35) if c.curv is not None else 0.
def ridge(c,a=.05): return ss(c.curv,a,.35) if c.curv is not None else 0.
# ---------------------------------------------------------------- metals
def metal(base,rough=.32,dirt=.5,rust=0.,hammer=.0006,scratch=1.,bright=1.12,tint=0,rustc=(.33,.17,.08),stain=(.16,.13,.10)):
    base=C(*base)
    def m(c):
        P=off(c); n=len(P); a=fbm(P,9,4); b=fbm(P+3.1,34,3); f=noise(P,150.); sc=np.abs(noise(np.ascontiguousarray(P*[1,1,.12]),420.)); sc2=np.abs(noise(np.ascontiguousarray((P@np.array([[.8,.6,0],[-.6,.8,0],[0,0,1]]))*[.1,1,1]),380.)); scr=(ss(sc,.10,.0)+ss(sc2,.08,0))*.5*scratch
        g=ss(a*.6+b*.5,.02,.62)*dirt; col=base*(1+.10*a+.05*f)[:,None]; col=col*(1-g[:,None]*.55)+C(*stain)*(g[:,None]*.40)
        col=col*(1+.10*scr[:,None]*(1-g[:,None])); r=rough+.10*b+.30*g+.05*f+.05*scr; mt=np.ones(n)*(1-.35*g); h=hammer*(noise(P,38.)*.6+noise(P+9,70.)*.4)-.00025*scr
        if rust>0: k=ss(a*.7+b*.55+cavity(c)*.4,.55-rust*.75,.85-rust*.55); col=col*(1-k[:,None])+(C(*rustc)*(1+.35*b+.25*f)[:,None])*k[:,None]; r=r*(1-k)+.86*k; mt=mt*(1-.9*k); h=h+k*.0005*(b+f)
        e=ridge(c) if c.curv is not None else (.8*np.exp(-c.d/.004) if c.d is not None and np.min(c.d)<8 else 0.); e=np.asarray(e)*(1-.5*g); col=col*(1+(bright-1)*2*np.atleast_1d(e)[:,None]) if np.ndim(e) else col; r=r-.08*e
        return dict(col=np.clip(col,0,1),rough=r,metal=mt,h=h,tint=tint*np.ones(n),grime=.25*g)
    return m
steel=metal((.66,.67,.70),.30,.45)
steel_bright=metal((.78,.79,.82),.22,.25)
steel_dark=metal((.30,.31,.34),.40,.5)
iron=metal((.43,.42,.42),.48,.7,rust=.25,hammer=.0011)
iron_rust=metal((.40,.37,.34),.55,.8,rust=.75,hammer=.0012)
black_iron=metal((.17,.17,.19),.42,.5,rust=.12,hammer=.0012,bright=1.6)
gold=metal((.86,.62,.27),.30,.45,stain=(.20,.11,.03))
gold_pale=metal((.88,.74,.46),.26,.3,stain=(.2,.13,.05))
bronze=metal((.66,.43,.22),.36,.55,stain=(.10,.13,.09))
copper=metal((.72,.40,.26),.34,.55,stain=(.09,.17,.14))
silver=metal((.83,.84,.86),.20,.3)
mithril=metal((.70,.77,.80),.20,.2)
def verdigris(c):
    r=bronze(c); P=off(c); k=ss(fbm(P,12,4)+.3*np.asarray(cavity(c)),.02,.45)*.75; r['col']=r['col']*(1-k[:,None])+C(.24,.43,.36)*(1+.2*noise(P,90.))[:,None]*k[:,None]; r['rough']=r['rough']*(1-k)+.85*k; r['metal']=r['metal']*(1-.85*k); return r
def fluted(m,n=9,depth=.0035,u0=.1,u1=.9):
    def g(c):
        r=dict(m(c)); q=(c.U-u0)/(u1-u0); k=ss(q,0,.06)*ss(q,1,.94); w=np.abs(np.sin(np.pi*q*n)); r['h']=r['h']+k*depth*(w**.6-1); r['grime']=r.get('grime',0)+.5*k*np.exp(-(w/.22)**2); return r
    return g
def lames(m,n,depth=.003,axis='v',lip=.0022):
    """overlapping horizontal plates"""
    def g(c):
        r=dict(m(c)); q=(c.W if axis=='v' else c.U)*n; f=q-np.floor(q); L=(c.Lv if axis=='v' else c.Lu)/n; x=f*L; i=np.floor(q); r['h']=r['h']+depth*(1-f)+lip*np.exp(-(x/.004)**2); r['grime']=np.clip(r.get('grime',0)+.9*np.exp(-((1-f)*L/.005)**2),0,1); r['col']=r['col']*(1+.10*np.exp(-((x-.002)/.003)**2)+.06*np.sin(i*2.4))[:,None]; return r
    return g
def etched(m,pat,depth=.0012,tone=.55,gild=None):
    def g(c):
        r=dict(m(c)); k=np.clip(pat(c),0,1); 
        if gild is not None: r=mix(r,gild(c),k); r['h']=r['h']+k*depth
        else: r['col']=r['col']*(1-(1-tone)*k)[:,None]; r['h']=r['h']-k*depth; r['rough']=r['rough']+.15*k
        return r
    return g
def scrolls(f=34.,w=.16):
    """flowing vine ornament"""
    def g(c):
        x,y=c.mu*f,c.mv*f; a=np.sin(x+1.3*np.sin(y*.9))*np.sin(y+1.3*np.sin(x*.9)); b=np.sin(x*2.1+2*np.sin(y*1.7))*np.cos(y*2.2); return ss(np.abs(a),w,w*.45)*.9+ss(np.abs(b),w*.6,w*.2)*ss(np.abs(a),.35,.6)
    return g
def knot(f=26.,w=.2):
    """angular interlace (dwarven)"""
    def g(c):
        x,y=c.mu*f,c.mv*f; X,Y=x+y,x-y; a=np.abs((X%2)-1); b=np.abs((Y%2)-1); over=(np.floor(X/2)+np.floor(Y/2))%2; l1=ss(a,w+.08,w-.04); l2=ss(b,w+.08,w-.04); gap1=ss(b,w+.22,w+.12); gap2=ss(a,w+.22,w+.12); return np.where(over>0,np.maximum(l1,l2*(1-gap2)),np.maximum(l2,l1*(1-gap1)))
    return g
def scales(m,pitch=.030,depth=.0035,point=.35,tone=.12):
    """fish / leaf scales, tips pointing to +v"""
    def g(c):
        r=dict(m(c)); n=np.maximum(np.round(c.Lu/pitch),4); x=c.U*n; y=c.mv/(pitch*.62); best=np.zeros(len(x)); idh=np.zeros(len(x)); top=np.full(len(x),-1e9)
        for k in(1,0,-1):
            j=np.floor(y)+k; sx=x+.5*(j%2); fx=sx-np.floor(sx)-.5; fy=(y-j); tip=1.55-point*np.abs(fx)*2.2-1.7*np.abs(fx)**3; ins=(fy>-.2)&(fy<tip)&(np.abs(fx)<.5); hh=.55+.45*fy/1.55-.5*fx*fx; z=hh-0*j; sel=ins&(top<-1e8); best=np.where(sel,hh,best); idh=np.where(sel,np.sin(j*12.9+np.floor(sx)*78.2)*43758.5%1,idh); edge=np.where(sel,tip-fy,9); top=np.where(sel,1,top)
            r['grime']=np.where(sel,np.clip(.8*np.exp(-(np.maximum(.12-fy,0)*0+np.minimum(np.abs(.5-np.abs(fx)),9))/.05),0,1),r.get('grime',0)); r['_e']=np.where(sel,edge,r.get('_e',9))
        e=r.pop('_e'); r['h']=r['h']+depth*best; r['col']=r['col']*(1+tone*(idh-.5)*2+.22*np.exp(-(e/.10)**2))[:,None]; r['col']=np.clip(r['col'],0,1); return r
    return g
def mail(base=(.40,.40,.42),pitch=.0135,dirt=.5,rust=0.):
    M=metal(base,.38,dirt,rust,0,0)
    def g(c):
        r=dict(M(c)); n=np.maximum(np.round(c.Lu/pitch),4) if c.param else None
        if c.param: x=c.U*n; y=c.mv/(pitch*.78)
        else: x=(c.P[:,0]+c.P[:,1])/pitch; y=c.P[:,2]/(pitch*.78)
        h=np.zeros(len(x))
        for k in(0,1):
            yy=y/2+.5*k; j=np.floor(yy); xx=x+.5*k; fx=(xx-np.floor(xx)-.5); fy=(yy-j-.5)*1.45; q=np.hypot(fx*1.02,fy); t=np.sqrt(np.maximum(1-((q-.47)/.17)**2,0)); lift=.5+.5*np.sign(fx)*(1 if k else -1)*0+.35*fy*(1 if k==0 else -1); h=np.maximum(h,t*(.75+lift*.35))
        r['h']=h*.0030; r['col']=r['col']*(.22+.95*h)[:,None]; r['metal']=r['metal']*ss(h,.05,.3); r['rough']=r['rough']+.35*(1-ss(h,.1,.6)); r['grime']=.2*(1-h); return r
    return g
# ---------------------------------------------------------------- organics
def leather(base,rough=.62,wear=.5,crease=.0007,stitch=True,tint=0):
    base=C(*base)
    def m(c):
        P=off(c); a=fbm(P,8,4); g=noise(P,210.)*.5+noise(P+5,120.)*.5; cr=np.abs(fbm(P+2,26,3)); k=ss(cr,.07,0)*ss(noise(P+9,13.),-.1,.4); w=ss(a+.35*noise(P,60.),.25,.75)*wear; e=ridge(c); 
        col=base*(1+.22*a+.10*g)[:,None]; col=col*(1-.35*k[:,None]); lt=np.minimum(base*1.7+.05,1); w=np.clip(w*.55+.5*np.asarray(e),0,1); col=col*(1-w[:,None])+lt*w[:,None]*(1+.1*g)[:,None]; h=.00022*g-crease*k; gr=.3*k
        if stitch and c.param and c.d is not None and np.min(c.d)<8:
            q=np.abs(c.d-.0085); dash=ss(np.abs((c.s/.011)%1-.5),.36,.30); t=ss(q,.0016,.0007)*dash; col=col*(1-t[:,None])+np.minimum(base*2.6+.12,.8)*t[:,None]; h=h+.0009*t-.0008*ss(q,.0035,.0012)*(1-dash)
        return dict(col=np.clip(col,0,1),rough=rough+.12*a+.1*k-.1*w,metal=0*a,h=h,tint=tint*np.ones(len(P)),grime=gr)
    return m
br_leather=leather((.30,.18,.10)); dk_leather=leather((.13,.09,.07)); red_leather=leather((.33,.10,.07)); tan_leather=leather((.45,.31,.18)); black_leather=leather((.075,.07,.075)); green_leather=leather((.15,.20,.11))
def cloth(base,tint=0.,fold=.004,ffreq=(26,26,5),rough=.86,trim=None,tw=.022,pattern=None,fray=.35,weave=.00015,dirt=.35):
    """trim: colour of a woven border along plate trims (uses W/U edges)"""
    base=C(*base)
    def m(c):
        P=off(c); a=fbm(P,6,4); f=noise(ax(c,ffreq),1.)*.6+noise(ax(c,np.array(ffreq)*2.1),1.)*.3; 
        if c.param: w=np.sin(c.mu*2*np.pi/.0045)*np.sin(c.mv*2*np.pi/.0045)
        else: w=noise(P,300.)
        col=np.broadcast_to(base,(len(P),3))*(1+.12*a+.14*f+.05*w)[:,None]; tn=np.full(len(P),float(tint)); h=fold*f+weave*w
        if pattern is not None:
            pc,pk,pt=pattern(c); col=col*(1-pk[:,None])+np.asarray(pc)*(1+.12*a+.12*f+.06*w)[:,None]*pk[:,None]; tn=tn*(1-pk)+pt*pk; h=h+.0006*pk
        if trim is not None and c.param:
            e=np.minimum(c.mv,c.Lv-c.mv) if trim[1]=='v' else (c.Lv-c.mv if trim[1]=='v1' else (c.mv if trim[1]=='v0' else np.minimum(np.minimum(c.mv,c.Lv-c.mv),np.minimum(c.mu+c.Lu/2,c.Lu/2-c.mu)) if trim[1]=='all' else np.minimum(np.minimum(c.Lv-c.mv,9),np.minimum(c.mu+c.Lu/2,c.Lu/2-c.mu)))); k=ss(e,tw+.002,tw-.001); s=c.mu/.018 if trim[1][0]=='v' else (c.mu+c.mv)/.018; zz=ss(np.abs((s%1)-.5)*2-np.clip(e/tw,0,1),.10,-.10); tc=C(*trim[0]); col=col*(1-k[:,None])+(tc*(.72+.34*zz)[:,None]*(1+.08*w)[:,None])*k[:,None]; tn=tn*(1-k); h=h+.0011*k+.0004*zz*k; rg=k
        lowd=ss(fbm(P+4,11,3)+0*a,.1,.6)*dirt; col=col*(1-.35*lowd[:,None])+C(.16,.12,.08)*.25*lowd[:,None]
        return dict(col=np.clip(col,0,1),rough=rough+.05*w,metal=0*a,h=h,tint=tn,grime=.35*ss(-f,.25,.7))
    return m
def fur(base,tip=None,l=(150,150,14),depth=.006,clump=1.):
    base=C(*base); tip=C(*(tip if tip is not None else np.minimum(base*1.9+.04,1)))
    def m(c):
        if c.param:
            q=np.stack([c.mu,c.mv*.10+.004*np.sin(c.mu*90),c.mu*0+c.seed],1); s=noise(np.ascontiguousarray(q+.02*fbm(off(c),18,2)[:,None]*[1,0,0]),330.)*.55+noise(np.ascontiguousarray(q*[.42,.8,1]+7),330.)*.6; lay=(c.mv/.045+.55*fbm(np.ascontiguousarray(np.stack([c.mu,c.mu*0,c.mv*.1],1)),30.,2))%1
        else: s=noise(ax(c,np.array(l)),1.)*.55+noise(ax(c,np.array(l)*.45),1.)*.6; lay=(c.P[:,2]/.05+.6*fbm(off(c),14,2))%1
        k=np.clip(.5+.36*s,0,1); a=fbm(off(c),7,3); lay=(lay+.30*s)%1; lay=np.minimum(lay,(1-lay)*6); col=base*(1-k[:,None])*.55+(base*.55+tip*.45)*k[:,None]*1.15+tip*.25*(k**4)[:,None]; col=col*(1+.18*a-.16*np.exp(-lay/.16))[:,None]
        return dict(col=np.clip(col,0,1),rough=.88-.1*k,metal=0*k,h=depth*(k*.7+.25*(1-lay)*clump),grime=.4*(1-k)**2)
    return m
def hair(base,tip=None):
    f=fur(base,tip,depth=.004,clump=.25)
    def m(c): r=dict(f(c)); r['rough']=r['rough']-.28; return r
    return m
def skin(base,blood=(.45,.16,.12),dark=None,pore=.00045,wrinkle=.0004,rough=.52,paint=None,mott=.12,vein=0.,zone=None):
    """zone(ctx,col)->col for blush, eye sockets, etc."""
    base=C(*base); dark=C(*(dark if dark is not None else base*.55))
    def m(c):
        P=off(c); a=fbm(P,7,4); b=fbm(P+1.7,30,3); p=noise(P,330.)*.6+noise(P+2,190.)*.5; cr=np.abs(fbm(np.ascontiguousarray(P*[1,1,1.6]+5),34,2)); w=ss(cr,.06,0)*ss(noise(P+9,11.),.0,.45); cv=np.asarray(cavity(c,.02)); rd=np.asarray(ridge(c,.03))
        col=base*(1+mott*a+.07*b+.05*p)[:,None]; col=col+(C(*blood)-col)*(.10*ss(b,0,.7)+.10*rd*np.ones(len(P)))[:,None]; col=col*(1-(.42*cv*np.ones(len(P)))[:,None])+dark*(.30*cv*np.ones(len(P)))[:,None]; col=col*(1+.10*rd*np.ones(len(P)))[:,None]; h=pore*p-wrinkle*w*.6; r=rough+.10*b-.08*rd+.06*p
        if vein>0: v=np.abs(fbm(np.ascontiguousarray(P*[1,1,.45]+11),16,2)); k=ss(v,.05,.01); h=h+vein*.0014*k; col=col*(1-.12*vein*k[:,None])
        o=dict(col=col,rough=r,metal=0*a,h=h,grime=.12*w)
        if zone is not None: zone(c,o)
        if paint is not None: k,pc=paint(c); k=np.clip(k*(ss(b+.4*p,-.75,-.2)),0,1); o['col']=o['col']*(1-k[:,None])+np.asarray(pc)*(1+.1*b)[:,None]*k[:,None]; o['rough']=o['rough']*(1-k)+.8*k
        o['col']=np.clip(o['col'],0,1); return o
    return m
def bone(base=(.74,.67,.52),dark=(.28,.20,.12),crack=.0010,rough=.62,age=.6,emis=None):
    base=C(*base); dark=C(*dark)
    def m(c):
        P=off(c); a=fbm(P,9,4); b=fbm(np.ascontiguousarray(P*[1,1,.35]+3),70,3); k=ss(np.abs(fbm(P+6,20,3)),.030,0)*ss(noise(P+3,16.),.1,.45); cv=np.asarray(cavity(c,0.)); g=np.clip(ss(a+.2*b,.0,.6)*age+cv*.9,0,1)*np.ones(len(P)); col=base*(1+.10*b)[:,None]; col=col*(1-.62*g[:,None])+dark*.62*g[:,None]; col=col*(1-.5*k[:,None]); return dict(col=np.clip(col,0,1),rough=rough+.15*a,metal=0*a,h=-crack*k+.0004*b,grime=.4*k+.3*cv*np.ones(len(P)))
    return m
def horn(base=(.35,.27,.19),tip=(.12,.10,.09),ring=.010,depth=.0022):
    base,tip=C(*base),C(*tip)
    def m(c):
        P=off(c); a=fbm(P,14,3); t=c.W if c.param else c.P[:,2]*0; s=noise(np.ascontiguousarray(np.stack([c.U*9,c.mv*3,0*c.U+c.seed],1)) if c.param else P*20,3.); q=np.sin(c.mv/ring*2*np.pi+1.8*a) if c.param else a; f=1-ss(t,.35,.85); col=base*(1-t[:,None])+tip*t[:,None]; col=col*(1+.18*a+.14*s+.12*q*f)[:,None]; return dict(col=np.clip(col,0,1),rough=.45+.15*a+.1*f,metal=0*a,h=depth*.5*q*f+.0006*s,grime=.35*ss(-q,.4,1)*f)
    return m
tusk=horn((.80,.72,.55),(.55,.44,.28),.02,.0008)
def wood(base=(.33,.21,.12),dark=(.13,.08,.05),rough=.72,plank=0.,ring=22.,gap=.0025):
    base,dark=C(*base),C(*dark)
    def m(c):
        if c.param and plank==0: q=np.stack([c.U*6*np.clip(c.Lu,.02,1)*6,c.mv*1.2,0*c.U+c.seed],1)
        elif c.param: q=np.stack([c.P[:,0]*8,c.P[:,2]*.9,c.P[:,1]*2+c.seed],1)
        else: q=c.P*[8,8,.9]
        q=np.ascontiguousarray(q); a=fbm(q,2.,3); g=np.abs(np.sin((q[:,0]*2.2+a*2.4)*np.pi)); f=noise(np.ascontiguousarray(q*[9,1,9]),6.); k=np.clip(.55*g+.35*f+.3*a,0,1); col=base*(1-k[:,None])+dark*k[:,None]*.8+base*.2*k[:,None]; h=-.0009*k+.0003*f; gr=.2*k
        if plank>0: x=c.P[:,0]/plank; i=np.floor(x); d=np.abs(x-i-.5); e=(0.5-d)*plank; col=col*(1+.20*np.sin(i*7.3+c.seed))[:,None]*(1-.75*ss(e,gap*1.3,gap*.4))[:,None]; h=h-.0030*ss(e,gap*1.8,gap*.5); gr=gr+.6*ss(e,.006,.001)
        w=ss(fbm(off(c),9,3),.2,.7)*.35; col=col*(1-w[:,None])+np.minimum(base*1.35+.03,1)*w[:,None]; return dict(col=np.clip(col,0,1),rough=rough+.12*k,metal=0*a,h=h,grime=gr)
    return m
ash_wood=wood((.46,.32,.19),(.20,.12,.07)); oak_wood=wood(); dark_wood=wood((.17,.11,.08),(.06,.04,.03)); white_wood=wood((.72,.66,.54),(.44,.37,.27),.55); bog_wood=wood((.21,.19,.16),(.07,.06,.05),.85)
def stone(base=(.42,.41,.39),rough=.88): 
    base=C(*base)
    def m(c): P=off(c); a=fbm(P,6,5); b=fbm(P+4,50,3); k=ss(np.abs(fbm(P+2,9,3)),.04,0); e=np.asarray(ridge(c)); return dict(col=np.clip(base*(1+.25*a+.18*b+.35*e)[:,None]*(1-.5*k[:,None]),0,1),rough=rough+.06*b,metal=0*a,h=.0016*b+.002*a-.004*k,grime=.4*k)
    return m
def glow(col,edge=None):
    col=C(*col); return lambda c:dict(col=np.tile(col,(len(c.P),1))*(1+.15*fbm(off(c),20,2))[:,None],rough=.6*np.ones(len(c.P)),metal=np.zeros(len(c.P)),h=0*c.P[:,0],emis=np.ones(len(c.P)))
def flat(col,rough=.7,metal=0.): col=C(*col); return lambda c:dict(col=np.tile(col,(len(c.P),1)),rough=rough*np.ones(len(c.P)),metal=metal*np.ones(len(c.P)),h=0*c.P[:,0])
def quilt(m,pitch=.055,depth=.006,shape='v'):
    """padded gambeson: vertical tubes or diamonds"""
    def g(c):
        r=dict(m(c)); n=np.maximum(np.round(c.Lu/pitch),4); x=c.U*n
        if shape=='v': w=np.abs(np.sin(np.pi*x)); 
        else: y=c.mv/pitch; w=np.minimum(np.abs(np.sin(np.pi*(x+y)*.5)),np.abs(np.sin(np.pi*(x-y)*.5)))
        r['h']=r['h']*.5+depth*np.sqrt(np.clip(w,0,1)); r['grime']=np.clip(r.get('grime',0)+.75*np.exp(-(w/.16)**2),0,1); return r
    return g
def brig(m,rm=None,px=.045,py=.042,r=.0042):
    """brigandine: rows of rivets on cloth/leather"""
    rm=rm or gold
    def g(c):
        a=m(c); n=np.maximum(np.round(c.Lu/px),4); x=c.U*n; j=np.floor(c.mv/py); y=c.mv/py-j; fx=x+.5*(j%2); fx=fx-np.floor(fx)-.5; d=np.hypot(fx*c.Lu/n,(y-.5)*py); k=ss(d,r*1.15,r*.8); o=mix(a,rm(c),k); o['h']=a['h']+np.sqrt(np.maximum(1-(d/r)**2,0))*r*.6-.0016*np.exp(-((y-.02)*py/.0035)**2)-.0016*np.exp(-((1-y)*py/.0035)**2); o['grime']=np.clip(a.get('grime',0)+.5*np.exp(-((d-r*1.2)/(r*.4))**2)+.5*np.exp(-(np.minimum(y,1-y)*py/.004)**2),0,1); return o
    return g
def wraps(m,pitch=.045,depth=.005,slant=.25):
    """bandage / strap windings round a limb"""
    def g(c):
        r=dict(m(c)); y=(c.mv if c.mv is not None else c.W*c.Lv)/pitch+slant*np.sin(2*np.pi*c.U)+.12*fbm(off(c),8,2)+c.U; f=y-np.floor(y); r['h']=r['h']*.5+depth*(1-f)*ss(f,0,.12); r['grime']=np.clip(r.get('grime',0)+.8*np.exp(-f/.09),0,1); r['col']=r['col']*(1+.08*np.sin(np.floor(y)*5.1))[:,None]; return r
    return g
