"""sheet.py out.png N clip [clip ...] : contact sheet, one row of N frames per clip (quick look, low samples)"""
import sys; from assemble import *; import motion; from PIL import Image
out,N,names=sys.argv[1],int(sys.argv[2]),sys.argv[3:]; YAW=float(os.environ.get('YAW','35')); S=reset(); arm,O=build(); studio(6); S.cycles.max_bounces=2; S.render.threads_mode='FIXED'; S.render.threads=int(os.environ.get('TH','2')); S.render.use_persistent_data=True; arm.rotation_euler=(0,0,math.radians(YAW)); w,h=250,270; big=float(os.environ.get('BIG','2.7')); camera((0,0,.95 if big<3 else 1.1),big,0,6,60,(w,h)); W_=Image.new('RGB',(w*N,h*len(names)))
if 'shatter' in ' '.join(names): import shatter
for r,n in enumerate(names):
    c=motion.all_clips([n])[n] if n in motion.C else shatter.load(n)
    for k in range(N):
        i=int(round(k*(len(c['D'])-1)/(N-(0 if c['loop'] else 1)))); pose(arm,c['D'][i],c['P'][i]); f=f'{out}.tmp.png'; shot(f); W_.paste(Image.open(f).convert('RGB'),(k*w,r*h))
W_.save(out); os.remove(f'{out}.tmp.png')
