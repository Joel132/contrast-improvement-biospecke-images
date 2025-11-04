
import numpy as np
import cv2, os
import cupy as cp
import cv2
def datapack(DIR='',I=0,first=0):
    '''Agrupate all the frames in a 3D array. The nd-array shape is [x,y,time]'''
     
    
    if DIR!='':
        allfiles=os.listdir(DIR)

    else:
        allfiles=os.listdir(os.getcwd())
        print('We will work with the images in',os.getcwd())

    #Create a list with all the .bmp files
    oimlist=[filename for filename in allfiles if  filename[:-4].isdecimal() and filename[-4:] in [".bmp",".BMP",'.png']]

    #Ascendent order to list
    oimlist=sorted(oimlist,key=lambda f: int(''.join(filter(str.isdigit, f))))
    
    
    if DIR!='':
        
        arr = np.array(cv2.imread( os.path.join(DIR,oimlist[first]),cv2.IMREAD_GRAYSCALE), dtype=np.float64)
        
    else:
        arr = np.array(cv2.imread(oimlist[first],cv2.IMREAD_GRAYSCALE), dtype=np.float64)
    
    f,c=arr.shape

    DATA=np.zeros(((f,c,len(oimlist)-first)),dtype=np.uint8)
    
    for i in range(0,DATA.shape[2]):
        
        if DIR!='':
            DATA[:,:,i] = np.array(cv2.imread(os.path.join(DIR,oimlist[i+first]),cv2.IMREAD_GRAYSCALE), dtype=np.uint8)
            
        else:
            DATA[:,:,i] = np.array(cv2.imread(oimlist[i+first],cv2.IMREAD_GRAYSCALE), dtype=np.uint8)
            
    return DATA

def fujii(data):
    
    data=data.astype(np.float64)
    NLIN  = data.shape[0];
    NCOL  = data.shape[1];
    NTIMES= data.shape[2];
    
    if NTIMES<2:
        raise Exception('Number of frames used are not enough.');
    
    
    Y = np.zeros((NLIN,NCOL));
            
    for k in range(0,NTIMES-1):
        Y = np.divide(np.abs(data[:,:,k] - data[:,:,k+1]),(data[:,:,k] + data[:,:,k+1] + np.finfo(float).eps)) + Y;
    
        
    Y=Y*200/(NTIMES-1)
    return Y

def fujii_inverse(data):
    
    data=data.astype(np.float64)
    NLIN  = data.shape[0];
    NCOL  = data.shape[1];
    NTIMES= data.shape[2];
    
    if NTIMES<2:
        raise Exception('Number of frames used are not enough.');
    
    
    Y = np.zeros((NLIN,NCOL));
            
    for k in range(0,NTIMES-1):
        Y = np.multiply(np.abs(data[:,:,k] - data[:,:,k+1]),(data[:,:,k] + data[:,:,k+1])) + Y;
    
        
    Y=Y*200/(NTIMES-1)
    return Y

def general_fujii(data, gr):
    
    data=data.astype(np.float64)
    datagr = np.abs(gr - data)
    NLIN  = data.shape[0];
    NCOL  = data.shape[1];
    NTIMES= data.shape[2];
    
    if NTIMES<2:
        raise Exception('Number of frames used are not enough.');
    
    
    Y = np.zeros((NLIN,NCOL));
            
    for k in range(0,NTIMES-1):
        Y = np.multiply(np.abs(data[:,:,k] - data[:,:,k+1]),510-(datagr[:,:,k] + datagr[:,:,k+1])) + Y;
    
        
    Y=Y*200/(NTIMES-1)
    return Y

def avd_full(data):
    data=data.astype(np.float64)
    NLIN  = data.shape[0];
    NCOL  = data.shape[1];
    NTIMES= data.shape[2];
    
    if NTIMES<2:
        raise Exception('Number of frames used are not enough')
    
    GAVD = np.zeros((NLIN,NCOL));
          
    for k in range(0,NTIMES-1):
 
        GAVD = np.abs(data[:,:,k] - data[:,:,k+1]) + GAVD;
    

    GAVD=GAVD/(NTIMES-1)
    return GAVD

def im_full(data):
    data=data.astype(np.float64)
    NLIN  = data.shape[0];
    NCOL  = data.shape[1];
    NTIMES= data.shape[2];
    
    if NTIMES<2:
        raise Exception('Number of frames used are not enough')
    
    GIM = np.zeros((NLIN,NCOL));
          
    for k in range(0,NTIMES-1):
 
        GIM = np.power(data[:,:,k] - data[:,:,k+1],2) + GIM;
    

    GIM=GIM/(NTIMES-1)
    return GIM

def mean_speckle(data):
    data=data.astype(np.float64)
    NLIN  = data.shape[0];
    NCOL  = data.shape[1];
    NTIMES= data.shape[2];
    
    if NTIMES<2:
        raise Exception('Number of frames used are not enough')
    
    
    return np.mean(data,axis=2)

def std_speckle(data):
    data=data.astype(np.float64)
    NLIN  = data.shape[0];
    NCOL  = data.shape[1];
    NTIMES= data.shape[2];
    
    if NTIMES<2:
        raise Exception('Number of frames used are not enough')
    
    
    return np.std(data,axis=2)


def fujii_gpu(data,out):
    '''
    Genera el fujii de data.\n
    data: debe ser un cupy array con shape [x,y,time] \n
    out: debe ser un cupy array donde se copia el resultado final
    '''
    
    data=data.astype(np.float64)
    R,C,N=data.shape
    diff=cp.diff(data)
    diff=cp.absolute(diff)
    summ=data[:,:,1:N] + data[:,:,0:(N-1)]
    aux=cp.nan_to_num(cp.divide(diff,summ))
    aux.sum(2,out=out)
    out=out*200/(data.shape[2]-1)

def avd_gpu(data,out):
    '''
    Genera el avd de data.\n
    data: debe ser un cupy array con shape [x,y,time] \n
    out: debe ser un cupy array donde se copia el resultado final
    '''
    data=data.astype(np.float64)
    aux=cp.diff(data)
    aux=cp.absolute(aux)
    aux.sum(2,out=out)
    

def std_gpu(data,out):
    '''
    Genera el std de data.\n
    data: debe ser un cupy array con shape [x,y,time] \n
    out: debe ser un cupy array donde se copia el resultado final
    '''
    data=data.astype(np.float64)
    data.std(2,out=out)
    out=out/(data.shape[2]-1)