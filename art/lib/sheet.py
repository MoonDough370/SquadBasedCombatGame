"""parallel contact sheet: sheet.py out.jpg res per view..."""
import sys,cv2,numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/user/SquadBasedCombatGame/art/lib')
def f(a):
    import quick; q=a.split(':'); return quick.view(q[0],*[None if x=='' else float(x) for x in q[1:]],res=int(sys.argv[2]))
if __name__=='__main__':
    per=int(sys.argv[3]); 
    with Pool(3) as p: ims=p.map(f,sys.argv[4:],chunksize=1)
    n=min(per,len(ims)); rows=[np.hstack(ims[i:i+n]+[np.zeros_like(ims[0])]*(n-len(ims[i:i+n]))) for i in range(0,len(ims),n)]; cv2.imwrite(sys.argv[1],np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,88])
