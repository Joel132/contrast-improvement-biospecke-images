from scipy.ndimage import grey_dilation, grey_erosion, grey_opening, grey_closing, median_filter, uniform_filter
from skimage.morphology import disk,square,rectangle
import cv2 as cv
import numpy as np 

def morfologia_multiescala(img,OCCO=False,iteraciones=3,ee1=1,ee2=3,tee='d',ww=0.75,wb=0.25):
    """Aplicar morfologia multiescala a una imagen

    Args:
        img (numpy.array): la imagen a ser modificada
        OCCO (bool, optional): usar filtro antiruido con apertura y cierre. Defaults to False.
        iteraciones (int, optional): cantidad de iteraciones. Defaults to 3.
        ee1 (int, optional): tamano del elemento estructurante mas pequeno. Defaults to 1.
        ee2 (int, optional): tamano del elemento estructurante mas grande. Defaults to 3.
        tee (char, optional): tipo de elemento estructurante, d: disk, s: square. Default to d
        w (int, optional): contraste weight. Default to 1

    Returns:
        numpy.array: imagen procesada
    """
    (m,n)=img.shape
    auxMorp=np.zeros((m,n,6))
    img=img.astype(np.int)
    tkernel = disk
    if tee == 's':
        tkernel = square
    mth=auxMorp[:,:,0]
    mbh=auxMorp[:,:,1]
    msth=auxMorp[:,:,2]
    msbh=auxMorp[:,:,3]
    tha=auxMorp[:,:,4]
    bha=auxMorp[:,:,5]
    e=tkernel(ee1)#cv.getStructuringElement(1,(3,3))
    auxMorp.fill(0)
    imgOriginal = img
    if OCCO:
        img=(0.5*grey_opening(grey_closing(img,footprint=e),footprint=e)+0.5*grey_closing(grey_opening(img,footprint=e),footprint=e))#OCCO FILTER
    for c in range(iteraciones):
    
        n_h=ee1+c
        n_h1=ee2+c
        if tee == 's':
            n_h+=c
            n_h1+=c
        strlen=tkernel(n_h)
        strlen1=tkernel(n_h1)
        bh=np.maximum(np.subtract(grey_erosion(grey_dilation(img,footprint=strlen),footprint=strlen1),img),0)#botton hat
        th=np.maximum(np.subtract(img,grey_dilation(grey_erosion(img,footprint=strlen),footprint=strlen1)),0)#top hat
        mth=np.maximum(th,mth)
        mbh=np.maximum(bh,mbh)
        if c==1:
            sth=th-tha
            sbh=bh-bha
            msth=np.maximum(sth,msth)
            msbh=np.maximum(sbh,msbh)
        elif c>1:
            sth=th-sth
            sbh=bh-sbh
            msth=np.maximum(sth,msth)
            msbh=np.maximum(sbh,msbh)
        tha=th
        bha=bh
    
    
    #result=imgOriginal+(ww*(mth+msth)-wb*(mbh+msth))
    result=imgOriginal+(ww*(mth+msth)-wb*(mbh+msbh))
    #if OCCO:
    #    result=0.5*grey_opening(grey_closing(result,structure=e),structure=e)+0.5*grey_closing(grey_opening(result,structure=e),structure=e)#OCCO FILTER
    return np.minimum(np.maximum(result,0),255)

def mediana_multiescala(img,OCCO=False,iteraciones=3,ee1=1,ee2=3,tee='d',ww=0.75,wb=0.25):
    """Aplicar morfologia multiescala a una imagen

    Args:
        img (numpy.array): la imagen a ser modificada
        OCCO (bool, optional): usar filtro antiruido con apertura y cierre. Defaults to False.
        iteraciones (int, optional): cantidad de iteraciones. Defaults to 3.
        ee1 (int, optional): tamano del elemento estructurante mas pequeno. Defaults to 1.
        ee2 (int, optional): tamano del elemento estructurante mas grande. Defaults to 3.
        tee (char, optional): tipo de elemento estructurante, d: disk, s: square. Default to d
        w (int, optional): contraste weight. Default to 1

    Returns:
        numpy.array: imagen procesada
    """
    (m,n)=img.shape
    auxMorp=np.zeros((m,n,6))
    img=img.astype(np.int)
    tkernel = disk
    if tee == 's':
        tkernel = square
    mth=auxMorp[:,:,0]
    mbh=auxMorp[:,:,1]
    msth=auxMorp[:,:,2]
    msbh=auxMorp[:,:,3]
    tha=auxMorp[:,:,4]
    bha=auxMorp[:,:,5]
    e=tkernel(ee1)#cv.getStructuringElement(1,(3,3))
    auxMorp.fill(0)
    imgOriginal = img
    if OCCO:
        img=(0.5*grey_opening(grey_closing(img,footprint=e),footprint=e)+0.5*grey_closing(grey_opening(img,footprint=e),footprint=e))#OCCO FILTER
    for c in range(iteraciones):
        n_h=ee1+c
        strlen=tkernel(n_h)
        filtered = median_filter(img,footprint=strlen)
        bh=np.maximum(np.subtract(filtered,imgOriginal),0)#botton hat
        th=np.maximum(np.subtract(imgOriginal,filtered),0)#top hat
        mth=np.maximum(th,mth)
        mbh=np.maximum(bh,mbh)
        if c==1:
            sth=th-tha
            sbh=bh-bha
            msth=np.maximum(sth,msth)
            msbh=np.maximum(sbh,msbh)
        elif c>1:
            sth=th-sth
            sbh=bh-sbh
            msth=np.maximum(sth,msth)
            msbh=np.maximum(sbh,msbh)
        tha=th
        bha=bh
    
    
    result=imgOriginal+(ww*(mth+msth)-wb*(mbh+msbh))
    #if OCCO:
    #    result=0.5*grey_opening(grey_closing(result,structure=e),structure=e)+0.5*grey_closing(grey_opening(result,structure=e),structure=e)#OCCO FILTER
    return np.minimum(np.maximum(result,0),255)

def mediana_iterativo(img,OCCO=False,iteraciones=3,ee1=1,ee2=3,tee='d',ww=0.75,wb=0.25):
    """Aplicar morfologia multiescala a una imagen

    Args:
        img (numpy.array): la imagen a ser modificada
        OCCO (bool, optional): usar filtro antiruido con apertura y cierre. Defaults to False.
        iteraciones (int, optional): cantidad de iteraciones. Defaults to 3.
        ee1 (int, optional): tamano del elemento estructurante mas pequeno. Defaults to 1.
        ee2 (int, optional): tamano del elemento estructurante mas grande. Defaults to 3.
        tee (char, optional): tipo de elemento estructurante, d: disk, s: square. Default to d
        w (int, optional): contraste weight. Default to 1

    Returns:
        numpy.array: imagen procesada
    """
    (m,n)=img.shape
    auxMorp=np.zeros((m,n,6))
    img=img.astype(np.int)
    tkernel = disk
    if tee == 's':
        tkernel = square
    mth=auxMorp[:,:,0]
    mbh=auxMorp[:,:,1]
    msth=auxMorp[:,:,2]
    msbh=auxMorp[:,:,3]
    tha=auxMorp[:,:,4]
    bha=auxMorp[:,:,5]
    e=tkernel(ee1)#cv.getStructuringElement(1,(3,3))
    auxMorp.fill(0)
    imgOriginal = img
    if OCCO:
        img=(0.5*grey_opening(grey_closing(img,footprint=e),footprint=e)+0.5*grey_closing(grey_opening(img,footprint=e),footprint=e))#OCCO FILTER
    for c in range(iteraciones):
        n_h=ee1
        n_h1=ee2+c
        strlen=tkernel(n_h)
        strlen1=tkernel(n_h1)
        filtered = median_filter(img,footprint=strlen)
        bh=np.maximum(np.subtract(filtered,img),0)#botton hat
        th=np.maximum(np.subtract(img,filtered),0)#top hat
        mth=np.maximum(th,mth)
        mbh=np.maximum(bh,mbh)
        if c==1:
            sth=th-tha
            sbh=bh-bha
            msth=np.maximum(sth,msth)
            msbh=np.maximum(sbh,msbh)
        elif c>1:
            sth=th-sth
            sbh=bh-sbh
            msth=np.maximum(sth,msth)
            msbh=np.maximum(sbh,msbh)
        tha=th
        bha=bh
        img=filtered
    
    
    result=imgOriginal+(ww*(mth+msth)-wb*(mbh+msbh))
    #if OCCO:
    #    result=0.5*grey_opening(grey_closing(result,structure=e),structure=e)+0.5*grey_closing(grey_opening(result,structure=e),structure=e)#OCCO FILTER
    return np.minimum(np.maximum(result,0),255)

def mediana_iterativo_simple(img,OCCO=False,iteraciones=3,ee1=1,ee2=3,tee='d',ww=0.75,wb=0.25):
    """Aplicar morfologia multiescala a una imagen

    Args:
        img (numpy.array): la imagen a ser modificada
        OCCO (bool, optional): usar filtro antiruido con apertura y cierre. Defaults to False.
        iteraciones (int, optional): cantidad de iteraciones. Defaults to 3.
        ee1 (int, optional): tamano del elemento estructurante mas pequeno. Defaults to 1.
        ee2 (int, optional): tamano del elemento estructurante mas grande. Defaults to 3.
        tee (char, optional): tipo de elemento estructurante, d: disk, s: square. Default to d
        w (int, optional): contraste weight. Default to 1

    Returns:
        numpy.array: imagen procesada
    """
    (m,n)=img.shape
    auxMorp=np.zeros((m,n,2))
    mth=auxMorp[:,:,0]
    mbh=auxMorp[:,:,1]
    img=img.astype(np.int)
    tkernel = disk
    if tee == 's':
        tkernel = square
    e=tkernel(ee1)#cv.getStructuringElement(1,(3,3))
    
    imgOriginal = img
    if OCCO:
        img=(0.5*grey_opening(grey_closing(img,footprint=e),footprint=e)+0.5*grey_closing(grey_opening(img,footprint=e),footprint=e))#OCCO FILTER
    for c in range(iteraciones):
        n_h=ee1
        strlen=tkernel(n_h)
        filtered = median_filter(img,footprint=strlen)
        bh=np.maximum(np.subtract(filtered,imgOriginal),0)#botton hat
        th=np.maximum(np.subtract(imgOriginal,filtered),0)#top hat
        mth=np.maximum(mth,th)
        mbh=np.maximum(mbh,bh)
        img=filtered
    
    
    result=imgOriginal+(ww*(mth)-wb*(mbh))
    #if OCCO:
    #    result=0.5*grey_opening(grey_closing(result,structure=e),structure=e)+0.5*grey_closing(grey_opening(result,structure=e),structure=e)#OCCO FILTER
    return np.minimum(np.maximum(result,0),255)

def mean_multiescala(img,r=3,i=3,a=1,b=1):
    img=img.astype(np.float)
    brillant_all = np.zeros(img.shape,np.float)
    dark_all = np.zeros(img.shape,np.float)
    for j in range(i):
        #r+=j bug
        #mean = uniform_filter(img,size=r+(j*2))#3,6,11 
        mean = uniform_filter(img,size=r+(j*2))#3,6,11 
        brillant=img - mean#positivo detalles brillantes, negativo detalles oscuros
        #dark=mean - img
        brillant_all=np.maximum(brillant_all,brillant)
        dark_all=np.minimum(dark_all,brillant)
    return np.minimum(np.maximum(np.rint(img + (a)*brillant_all + (b)*dark_all),0),255)

def mean_multiescala_nei(img,r=3,i=3,a=1,b=1,nei=True):
    img=img.astype(np.float)
    brillant_all = np.zeros(img.shape,np.float)
    dark_all = np.zeros(img.shape,np.float)
    brillant_nei_all = np.zeros(img.shape,np.float)
    dark_nei_all = np.zeros(img.shape,np.float)
    for j in range(i):
        mean = uniform_filter(img,size=r+(j*2))#3,6,11 
        brillant=img - mean#positivo detalles brillantes, negativo detalles oscuros
        dark=mean - img

        if j>0 and nei:
            brillant_nei_all=np.maximum(brillant_nei_all,brillant-brillant_before)
            dark_nei_all=np.maximum(dark_nei_all,dark-dark_before)
            
        brillant_all=np.maximum(brillant_all,brillant)
        dark_all=np.maximum(dark_all,dark)

        brillant_before=brillant
        dark_before=dark

    return np.minimum(np.maximum(np.rint(img + (a)*(brillant_all+brillant_nei_all) - (b)*(dark_all+dark_nei_all)),0),255)

#http://dx.doi.org/10.1007/978-3-030-68285-9_18 occo
#sin occo escala vecina multiescala https://doi.org/10.1016/j.optlastec.2011.07.009
def morfologia_multiescala_nei(img,OCCO=False,iteraciones=3,ee1=1,ee2=3,tee='d',ww=0.75,wb=0.25,nei=False):
    """Aplicar morfologia multiescala a una imagen

    Args:
        img (numpy.array): la imagen a ser modificada
        OCCO (bool, optional): usar filtro antiruido con apertura y cierre. Defaults to False.
        iteraciones (int, optional): cantidad de iteraciones. Defaults to 3.
        ee1 (int, optional): tamano del elemento estructurante mas pequeno. Defaults to 1.
        ee2 (int, optional): tamano del elemento estructurante mas grande. Defaults to 3.
        tee (char, optional): tipo de elemento estructurante, d: disk, s: square. Default to d
        w (int, optional): contraste weight. Default to 1

    Returns:
        numpy.array: imagen procesada
    """
    (m,n)=img.shape
    auxMorp=np.zeros((m,n,6))
    img=img.astype(np.int)
    tkernel = disk
    if tee == 's':
        tkernel = square
    mth=auxMorp[:,:,0]
    mbh=auxMorp[:,:,1]
    msth=auxMorp[:,:,2]
    msbh=auxMorp[:,:,3]
    tha=auxMorp[:,:,4]
    bha=auxMorp[:,:,5]
    e=tkernel(ee1)#cv.getStructuringElement(1,(3,3))
    auxMorp.fill(0)
    imgOriginal = img
    if OCCO:
        img=(0.5*grey_opening(grey_closing(img,footprint=e),footprint=e)+0.5*grey_closing(grey_opening(img,footprint=e),footprint=e))#OCCO FILTER
    for c in range(iteraciones):
    
        n_h=ee1+c
        n_h1=ee2+c
        if tee == 's':
            n_h+=c
            n_h1+=c
        strlen=tkernel(n_h)
        strlen1=tkernel(n_h1)
        bh=np.maximum(np.subtract(grey_erosion(grey_dilation(img,footprint=strlen),footprint=strlen1),img),0)#botton hat
        th=np.maximum(np.subtract(img,grey_dilation(grey_erosion(img,footprint=strlen),footprint=strlen1)),0)#top hat
        mth=np.maximum(th,mth)
        mbh=np.maximum(bh,mbh)
        if c>0 and nei:
            sth=th-tha
            sbh=bh-bha
            msth=np.maximum(sth,msth)
            msbh=np.maximum(sbh,msbh)
        tha=th
        bha=bh
    
    
    #result=imgOriginal+(ww*(mth+msth)-wb*(mbh+msth))
    result=imgOriginal+(ww*(mth+msth)-wb*(mbh+msbh))
    #if OCCO:
    #    result=0.5*grey_opening(grey_closing(result,structure=e),structure=e)+0.5*grey_closing(grey_opening(result,structure=e),structure=e)#OCCO FILTER
    return np.minimum(np.maximum(result,0),255)