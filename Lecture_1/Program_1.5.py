# -*- coding: utf-8 -*-
"""
Created on Tue Sep 15 12:18:15 2020

@author: medisp-2
"""

import numpy as np
import matplotlib.pyplot as plt
import numpy as np


#-------------------------------------------------------------------
def formFakeData(nClasses,nFeats,dist):#====form fake data============ 
      
    Ndata=[];mu_s=[];sigmas_s=[]
    for i in range(nClasses):
        Ndata=np.append(Ndata,50)
        mu_s=np.append(mu_s,i*dist)
        sigmas_s=np.append(sigmas_s,0.25)
        
        
    Ndata=np.asarray(Ndata,int);
    mu_s=np.asarray(mu_s,float);
    sigmas_s=np.asarray(sigmas_s,float)

    X=np.zeros((np.sum(Ndata),nFeats),float)
    y=np.zeros(np.sum(Ndata),int);ic=0;
    
    for iClasses in range(nClasses):
        for n in range (Ndata[iClasses]):
            X[ic]=np.random.normal(mu_s[iClasses],sigmas_s[iClasses],nFeats)
            y[ic]=iClasses
            ic=ic+1;
    fNames=[]
    fNames=np.asarray(fNames)
    for i in range(nFeats):
        fNames=np.append(fNames,'Feat_'+str(i))
    print("Feature Names",end='');print(fNames)        

    return(X,y,fNames)


from numpy import where
#------------------------------------------------------------------
def plot2dClusterScatterDiagram(X,y,Title,fNames):
    nClasses=max(y)+1
    for iClass in range(nClasses):
        x= where(y == iClass)
        plt.scatter(X[x, 0], X[x, 1])
    plt.grid();plt.title(Title);
    plt.xlabel(fNames[0]);plt.ylabel(fNames[1])
    z=[]
    for i in range(nClasses):
        z=np.append(z,"class"+str(i+1))
    plt.legend(z,loc='best')


#----------------------------------------------------------------------    
#read data
nClasses=3 #desired classes of fake data
nFeats=2 #desired features of fake data
dist=0.5 #between classes distance *******************
(X,y,fNames)=formFakeData(nClasses,nFeats,dist)
#4. Classify
from sklearn.neighbors import NearestCentroid
MDCmodel = NearestCentroid()

X_train=X
y_train=y
y_test=[]


MDCmodel.fit(X_train,y_train)
for i in range(np.size(X,0)):
    X_test=X[i,:]
   
    X_test=np.asarray(X_test)
    X_test=X_test.reshape(1,-1)
    classified= MDCmodel.predict(X_test)
    y_test.append(classified)

#5. Calculate accuracy
y_test=np.asarray(y_test);y_test=y_test.reshape(1,-1);

import moduleUtils as U
print(np.shape(y_test))
# y_test=y_test[0,:]
y_test=y_test.flatten()
print(np.shape(y_test))
# U.RETURN()

z=y_train-y_test
accuracy=np.sum(z==0)
percAccuracy=100*accuracy/len(X)
print("correctly classified: %4d out of %4d" % (accuracy,len(X)));
print("percent Accuracy: %4.2f%%"% percAccuracy)

    #-------Plot clusters found by Clustering Algorithm-------------
    
if (nFeats==2):
    fz=12;plt.figure(figsize=(fz,0.5*fz));
    #-------------Plot original data scatter  ----------------------
    plt.subplot(1,2,1)
    Title='scatter diagram'
    plot2dClusterScatterDiagram(X,y_train,Title,fNames)
    #-------------Plot scatter of classes    -------------------
    

    print(np.shape(y_train));print(np.shape(y_test))
    plt.subplot(1,2,2)
    Title="Classified data Scatters"
    plot2dClusterScatterDiagram(X,y_test,Title,fNames)
    plt.show()

