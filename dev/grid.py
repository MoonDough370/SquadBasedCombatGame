import cv2,numpy as np,sys
S='/home/user/work/shots/'; n=sys.argv[2:]; c=int(sys.argv[1]); i=[cv2.imread(S+k+'.jpg') for k in n]; cv2.imwrite(S+'m.jpg',np.vstack([np.hstack(i[k:k+c]) for k in range(0,len(i),c)]))
