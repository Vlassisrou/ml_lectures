# -*- coding: utf-8 -*-


#cluster analysis
import numpy as np
import moduleUtils as U
import matplotlib.pyplot as plt
from numpy import unique, where

#-----------------------functions------------------
def findCentroids(Class,y):
    #construct 2 classes with available patterns in Class
    N=np.size(Class,0)
    k1=[];k2=[]
    ic1=0;ic2=0;
   
    for i in range(N):
        if(y[i]==0):
            k1.append(i)
            ic1=ic1+1
        if(y[i]==1):
            k2.append(i)
            ic2=ic2+1
    #re-structure the 2 classes        
    C1=Class[k1,:];
    C2=Class[k2,:];
    # print(C1);print(C2)
        
    # find the class centroids 

    mC1=np.mean(C1,0);
    mC2=np.mean(C2,0);
    # print(mC1);print(mC2)
    
    if(len(mC1)==1): mC1=C1;
    if(len(mC2)==1): mC2=C2;
    
    Centroids=[mC1,mC2]
    Centroids=np.asarray(Centroids)
    return(Centroids)
#-----------------------------------------
def iterClusters(Class,yy,Centroids):
        
    nSamples=np.size(Class,0);nClasses=2;nFeats=np.size(Class,1)
    
    #find distances of each pattern from class centroids
    d=np.zeros((nSamples,nFeats),float)
    y1=[]
    dist=0.0
    
    for i in range(nSamples):
        y1.append(yy[i])
        for j in range (nFeats):
            dist=(Class[i,0]-Centroids[j,0])**2 + (Class[i,1]-Centroids[j,1])**2
            d[i,j]=dist
            # print('%4.2f'%dist)
    #form new class labels vector y using new centroid distances             
        if(d[i,0]<d[i,1]): 
            t=0 
        else:
            t=1
        #change class label only if different from initial that in yy     
        if(yy[i] != t):
            y1[i]=t
    #turn class labels y1 from list to np.array        
    y1=np.asarray(y1)        
    return(y1)
#------------------------------------------
def plot2dClusterScatterDiagram(X,y,Title,fNames,Centroids):
    nClasses=max(y)+1
    for iClass in range(int(nClasses)):
         x= where(y == iClass)
         plt.scatter(X[x, 0], X[x, 1],s=2**7)         
    z=[]     
    for iClass in range(int(nClasses)):
         plt.plot(Centroids[iClass,0],Centroids[iClass,1],'*',
                  markersize=18,
                  markeredgewidth=1.5,
                  markeredgecolor='k', 
                  alpha =1) 
         z=np.append(z,'class '+str(iClass+1))    
         
    for i in range(int(nClasses)):
        B="Centroid"+str(i+1)
        z=np.append(z,B)
    
 
    plt.grid();plt.title(Title);
    plt.xlabel(fNames[0]);plt.ylabel(fNames[1])
    # print(z)
    
    plt.legend((z),loc='best')    
    
        

#-----------------------------------------------------------------
#----------------MAIN PROGRAM-------------------------------------
#-----------------------------------------------------------------


U.cls()

chooseData=1
if (chooseData==0):
    Class=[ [2,4], [7,2], [3,2],[6,3],[5,1] ]
    # Class=[ [5,3], [3,7], [5,2],[4,2]] 
    Class=np.asarray(Class)
    N=np.size(Class,0)

elif(chooseData==1):
    N=100
    Class=np.zeros((N,2),float)
    Class=np.round(np.random.rand(N,2)*50)

N2=np.round((N/2))
y=np.zeros(N)
y[int(N2):int(N)]=1
print(y)
# U.RETURN()
ystart=y

for iters in range(50):
    print('---------------Iteration:%d-----------'%(iters+1))
    #find centroids for 2 classes
    Centroids=findCentroids(Class,y)
    print('Centroids:\n',Centroids)
    fz=10;plt.figure(figsize=(fz,0.7*fz));

    Title='k-means:, convergence after : '+str(iters+1)+' iterations' ;
    fNames=['feat1 ', 'feat2 ']
    plot2dClusterScatterDiagram(Class,y,Title,fNames,Centroids);
    

    plt.show()
    #-------------------------------------------
    #calculate new labels
    y1=iterClusters(Class,y,Centroids)
    # print('Labels',y1)
    #calculate differences in labels
    Z=np.sum(np.abs(y-y1))
    if(Z==0):
        break
    
    #change the pattern Label vector  
    y=y1     
