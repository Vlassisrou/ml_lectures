

import numpy as np
import matplotlib.pyplot as plt
import moduleUtils as Ut
from numpy import unique
from numpy import where
import moduleUtils as U
import os
os.environ["OMP_NUM_THREADS"] = "1"
#-------------------------------------------------------------------
def formFakeData(nClasses,nFeats,dist):#====form fake data============ 
    Ndata=[];mu_s=[];sigmas_s=[]
    for i in range(nClasses):
        Ndata=np.append(Ndata,150)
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
    print(fNames)        

    return(X,y,fNames)
#------------------------------------------------------------------
def clusteringAlgorithms(X,y,chooseClustering,n_clusters):
    Alg=''
    
    if(chooseClustering==0):#KMEANS
        from sklearn.cluster import KMeans
        model = KMeans(n_clusters=n_clusters, n_init='auto',algorithm='elkan')
        yNew =model.fit_predict(X,y)
        Alg='KMEANS clustering'

    elif(chooseClustering==1):#Birch
        from sklearn.cluster import Birch
        mdl = Birch(threshold=0.05, n_clusters=int(n_clusters))
        mdl.fit(X)
        yNew = mdl.predict(X)
        Alg='BIRCH clustering'
    
    elif(chooseClustering==2):#Hierarchical Scattering (AgglomerativeClustering)
        from sklearn.cluster import AgglomerativeClustering
        mdl = AgglomerativeClustering(n_clusters=n_clusters,affinity='euclidean')
        mdl.fit(X)
        yNew=mdl.fit_predict(X)
        Alg='HIERARHICAL clustering'
    
    elif(chooseClustering==3):#Gaussian Mixture
        from sklearn.mixture import GaussianMixture
        n_clusters=nClasses
        mdl = GaussianMixture(n_clusters)
        mdl.fit(X)
        yNew = mdl.predict(X)
        Alg='GAUSSIAN MIXTURE MODELS clustering'
        
    
    elif(chooseClustering==4):#spectral clustering 
        
        from sklearn.cluster import SpectralClustering
        n_clusters=nClasses
        mdl = SpectralClustering(n_clusters)
        mdl.fit(X)
        yNew = mdl.fit_predict(X)
        Alg='Spectral clustering'
    
    elif(chooseClustering==5):#Affinity scattering 
        from sklearn.cluster import AffinityPropagation
        #difficult to define number of expected clu8sters
        mdl = AffinityPropagation(preference=-10,damping=0.9)
        mdl.fit(X)
        yNew = mdl.predict(X)
        Alg='Affinity clustering'
    
    elif(chooseClustering==6):#DBSCAN scattering 
        from sklearn.cluster import DBSCAN
        #https://www.geeksforgeeks.org/implementing-dbscan-algorithm-using-sklearn/
        # https://www.kdnuggets.com/2020/04/dbscan-clustering-algorithm-machine-learning.html
        mdl = DBSCAN(eps = 0.29, min_samples = 40).fit(X) 
        yNew = mdl.fit_predict(X)
        Alg='DBSCAN clustering'
        
    elif(chooseClustering==7):#MeanShift scattering 
        #https://www.machinecurve.com/index.php/2020/04/23/how-to-perform-mean-shift-clustering-with-python-in-scikit/
        from sklearn.cluster import MeanShift, estimate_bandwidth
        bandwidth = estimate_bandwidth(X, quantile=0.2, n_samples=np.size(X,0))
        mdl = MeanShift(bandwidth=bandwidth)
        yNew = mdl.fit_predict(X)
        Alg='MeanShift clustering'
        #make a list of unique clusters i.e. [0 1] for 2 clusters
      
    #rank yNew and X accordingly
    yNew1=np.sort(yNew,0)
    indxX=np.argsort(yNew)
    X1=X[indxX] 
    #make a list of unique clusters i.e. [0 1] for 2 clusters
    clusters = unique(yNew1)
    return (X1,yNew1,clusters,Alg)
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

#===============================================
#=========   MAIN PROGRAM ======================
#===============================================

t1=Ut.tic()
Ut.cls()

nClasses=4#desired classes of fake data
nFeats=2#desired features of fake data
dist=0.35#between classes distance *******************
(X,y,fNames)=formFakeData(nClasses,nFeats,dist)
# U.RETURN()  
nClasses=max(y)+1#increase by one to get the right number of classes

#transfer X,y,fNames into numpy arrays
X=np.asarray(X);y=np.asarray(y)
fNames=np.asarray(fNames)

#choose features 1 2 
indx=[0,1];X=X[:,indx];fNames=fNames[indx]
# class1=X[(y==0)];class2=X[(y==1)]
n_clusters=nClasses#define number of clusters to form  
nFeats=len(fNames)#get number of features from length of fNames
feats=[0,1];feats=np.asarray(feats)

#--- Choose Clustering Algorithm --------------------------------
clusterAlgorNames=["0:K-means"]  

chooseClustering=3
(X,yNew,clusters,Alg)=clusteringAlgorithms(X,y,chooseClustering,n_clusters)

#-------Plot clusters found by Clustering Algorithm-------------

if (nFeats==2):
    fz=12;plt.figure(figsize=(fz,0.5*fz));
    #-------------Plot original data scatter  ----------------------
    plt.subplot(1,2,1)
    Title='data scatter diagram'
    plot2dClusterScatterDiagram(X,y,Title,fNames)
    #-------------Plot scatter of classes    -------------------
    plt.subplot(1,2,2)
    Title="scatter of clusters, algorithm: "+clusterAlgorNames[chooseClustering]
    plot2dClusterScatterDiagram(X,yNew,Title,fNames)
    plt.show()


#Calculate % accuracy of Clustering prediction 

#get the difference between y and y_new    
z=np.abs(y-yNew);z=np.sum(z)
#calculate the accuracy of clustering
accuracy=100*((np.size(X,0)-z)/np.size(X,0))
print("accuracy= %4.2f %%" % accuracy)

Ut.toc(t1,'') 



