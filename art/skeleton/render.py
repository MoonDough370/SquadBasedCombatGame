"""render.py views|closeup|pose|frames ... : pictures and preview frames, taken from the finished .blend"""
import sys; from assemble import *; import motion
HERE=os.path.dirname(os.path.abspath(__file__)); BL=os.path.normpath(HERE+'/../blend/skeleton_hero.blend'); mode=sys.argv[1]
bpy.ops.wm.open_mainfile(filepath=BL); S=bpy.context.scene; arm=bpy.data.objects['Skeleton_Rig']; S.render.threads_mode='FIXED'; S.render.threads=int(os.environ.get('TH','2')); S.cycles.samples=int(os.environ.get('SPP','64')); S.render.use_persistent_data=True
def play(n,f): A=bpy.data.actions[n]; arm.animation_data.action=A; arm.animation_data.action_slot=A.slots[0]; S.frame_set(f)
def turn(y): arm.rotation_euler=(0,0,math.radians(y))
if mode=='views':          # out dir, then view names
    V=dict(front=0,left=-90,back=180,right=90)
    for n in sys.argv[3:]: play('idle',1); turn(V[n]); camera((0,0,.93),2.02,0,3,85,(1200,1600)); shot(f'{sys.argv[2]}/{n}.png')
elif mode=='shot':         # out clip frame yaw cx,cy,cz size pitch WxH
    for j in sys.argv[2:]: o,n,f,y,c,z,p,wh=j.split(':'); play(n,int(f)); turn(float(y)); camera(tuple(map(float,c.split(','))),float(z),0,float(p),85,tuple(map(int,wh.split('x')))); shot(o)
elif mode=='frames':       # out dir, k, n : every second frame of every clip, shared between n processes
    d,k,N=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); only=sys.argv[5:]; os.makedirs(d,exist_ok=True); S.cycles.max_bounces=2; turn(32); j=0
    for A in bpy.data.actions:
        if only and A.name not in only: continue
        e=int(A.frame_end); fr=list(range(1,e+(0 if A.use_cyclic else 1),2))
        for f in fr:
            j+=1
            if j%N!=k: continue
            p=f'{d}/{A.name}.{f:04d}.png'
            if os.path.exists(p): continue
            play(A.name,f); camera((0,0,.92 if A.name!='jump' else 1.05),2.75,0,6,70,(480,480)); shot(p)
