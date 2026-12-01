import numpy as np
import matplotlib.pyplot as plt
import moduleUtils as Ut
from numpy import unique
from numpy import where
import moduleUtils as U
import random
#-------------------------------------------------------------------

def loadData():
        fNames=['mean','standard Deviation','skewness','kurtosis']
        class1=[#Cervical cancer 5-years Non-survivors 
                [91.13,       22.355,       0.027635,       2.8102],
                [90.575,      29.5,         0.58353,       2.5318],
                [92.832,       28.751,      0.33067,       2.7629],
                [88.181,       28.642,      0.27494,      2.4152],
                [90.709,       30.939,      0.37855,       2.4851],
                [104.05,       35.792,      0.52814,       2.7435],
                [98.342,       36.193,      0.35172,       2.2441],
                [99.269,       26.342,       0.1492,       2.5312],
                [94.845,       31.323,      0.29206,       2.4237],
                [161.65,       17.314,      0.54258,       2.4952],
                [139.76,       19.887,      0.67346,       2.5673],
                [146.79,       20.749,      0.59332,       2.5536],
                [135.71,       21.629,       0.7011,       2.6016],
                [132.78,       19.188,      0.68376,       2.6227],
                [144.19,       19.955,      0.56923,       2.5648],
                [137,          22.193,      0.62745,       2.5139],
                [130.64,       20.973,      0.75887,       2.6656],
                [138.88,        20.66,      0.63738,       2.7213],
                [131.78,       22.323,      0.74514,       2.6985],
                [132.77,       22.599,       0.7028,       2.6367],
                [138.33,        21.06,      0.51725,       2.7121],
                [142.46,       26.016,      0.57662,       2.4987],
                [158.37,       22.355,      0.46325,       2.5201],
                [132.62,       22.586,      0.72381,       2.7383],
                [154.72,       21.404,      0.54958,       2.4043],
                [140.22,       26.547,      0.54553,       2.4363],
                [140.45,       25.769,      0.47033,       2.5039],
                [138.71,       25.652,      0.58671,       2.5203],
                [138.46,       25.098,      0.59268,       2.5743],
            ]
        class2 =[#Cervical cancer 5-years survivors
                [131.35,        38.58,      0.23894,       2.9015],
                [164.11,       21.972,   -0.0013328,       2.7228],
                [150.05,       22.108,     0.085606,       2.8163],
                [169.52,       22.394,      0.10823,       2.6467],
                [159.44,        23.22,   -0.0020959,        2.585],
                [145.39,       16.517,      0.12471,       2.3972],
                [108.82,       24.038,       0.2161,       2.3497],
                [127.11,       22.186,      0.18473,       2.2985],
                [130.45,       17.907,      0.42612,       2.5721],
                [118.8 ,      25.907 ,     0.29538 ,      2.6881],
                [138.8 ,      25.896 ,     0.36752 ,      2.5331],
                [151.18,       18.881,      0.41188,       2.8039],
                [156.28,       24.799,      0.13559,       2.4917],
                [153.32,       29.878,      0.11923,       2.3113],
                [140.85,       27.791,      0.27059,       2.3632],
                [140.92,       29.667,      0.16173,       2.3855],
                [137.01,       29.869,      0.18743,        2.397],
                [147.71,       28.388,     0.054598,       2.4727],
                [113.36,       29.952,      0.39364,       2.5637],
                [123.92,       30.482,      0.23871,       2.4988],
                [136.87,       23.505,      0.22786,       2.4613],
                [136.36,       24.655,      0.19578,       2.4035],
                [130.26,         27.7,      0.17439,        2.505],
                [143.38,       26.278,      0.10052,       2.4845],
                [138.7 ,      26.622 ,     0.31597,       2.3737],
                [149.64,       24.757,      0.20055,       2.3103],
       
        ]
        N1=np.size(class1,0);N2=np.size(class2,0);
        X = np.concatenate((class1, class2), axis=0)
        y= np.concatenate((np.zeros(N1, int),np.ones(N2, int)), axis=0)
        X=np.asarray(X,float)
        y=np.asarray(y,int)
        fNames=np.asarray(fNames)
        return(X,y,fNames)
#-----------------------------------------------------------------

def clusteringAlgorithms(X,y,chooseClustering,n_clusters):
    Alg=''
    nClasses=n_clusters

    if(chooseClustering==0):#KMEANS
        from sklearn.cluster import KMeans
        mdl = KMeans(n_clusters=n_clusters, n_init='auto',algorithm='elkan')
        yNew = mdl.fit_predict(X)
        Alg='KMEANS clustering'
        
    elif(chooseClustering==1):#Birch
        from sklearn.cluster import Birch
        mdl = Birch(threshold=0.05, n_clusters=int(n_clusters))
        mdl.fit(X)
        yNew = mdl.predict(X)
        Alg='BIRCH clustering'
    
    elif(chooseClustering==2):#Hierarchical Scattering (AgglomerativeClustering)
        from sklearn.cluster import AgglomerativeClustering
        mdl = AgglomerativeClustering(n_clusters=n_clusters,metric='euclidean')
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
        mdl = DBSCAN(eps = 0.3, min_samples = 30).fit(X) 
        yNew = mdl.fit_predict(X)
        Alg='DBSCAN clustering'
     
    elif(chooseClustering==7):#MeanShift scattering 
        #https://www.machinecurve.com/index.php/2020/04/23/how-to-perform-mean-shift-clustering-with-python-in-scikit/
        from sklearn.cluster import MeanShift, estimate_bandwidth
        bandwidth = estimate_bandwidth(X, quantile=0.2, n_samples=np.size(X,0))
        mdl = MeanShift(bandwidth=bandwidth)
        yNew = mdl.fit_predict(X)
        Alg='MeanShift clustering'
    #rank yNew and X accordingly

    yNew_unsorted = yNew.copy()
    yNew1=np.sort(yNew,0)
    indxX=np.argsort(yNew)
    X1=X[indxX]
    #make a list of unique clusters i.e. [0 1] for 2 clusters
    clusters = unique(yNew1)
    return (X1,yNew1,yNew_unsorted,clusters,Alg)    
#------------------------------------------------------------------
def my_nchoosek(nFeats, nCombs):
    from itertools import combinations
    x = list(range(0, nFeats))
    x = np.asarray(x, int)
    L = [c for c in combinations(x, nCombs)]
    return L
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

(X_all,y_all,fNames_all)=loadData()
nClasses=max(y_all)+1

#indx=[0,1];X=X[:,indx];fNames=fNames[indx]
n_clusters=nClasses  

#feats=[0,1];feats=np.asarray(feats)
total_feats=len(fNames_all)
combinations_list=my_nchoosek(total_feats,2)
best_accuracy=-1
best_combo=[]
best_fNames=[]


chooseClustering=2




# repeat clustering for 10 epochs for clustering algorithm consistency 
for combo in combinations_list:
    indx=list(combo)
    X=X_all[:,indx]
    fNames=fNames_all[indx]
    nFeats=len(fNames)
    ePochArray=np.array([])

    for iEpoch in range(10):
    #--- Choose Clustering Algorithm --------------------------------
    # (X,y,fNames)=formFakeData(nClasses,nFeats,dist)
        clusterAlgorNames=["0:K-means", "1:Birch", "2:Hierarchical", 
                            "3:Gaussian mixture Models",  
                            "4.Spectral clustering","5.Affinity clustering",
                            "6.DBSCAN", "7.MeanShift"]  
        (Xnew,yNew,yNew_unsorted,clusters,Alg)=clusteringAlgorithms(X,y_all,chooseClustering,n_clusters)
    #-------Plot clusters found by Clustering Algorithm-------------
        from sklearn.metrics import accuracy_score
        from sklearn.metrics import confusion_matrix

        # Υπολογισμός accuracy με βάση το overlap των συστάσεων (λειτουργεί για οποιονδήποτε αριθμό clusters)
        cm = confusion_matrix(y_all, yNew)
        # Βρίσκουμε τη μέγιστη αντιστοιχία ανάμεσα στα clusters και τις πραγματικές κλάσεις
        accuracy = np.sum(np.max(cm, axis=0)) / len(y_all) * 100
        z=np.abs(y_all-yNew_unsorted);z=np.sum(z)
    print('z=',z)
    print(f"accuracy = {accuracy:4.2f} %")
    ePochArray = np.append(ePochArray, accuracy)
        
        #print('z=',z)
        #accuracy=100*((np.size(X,0)-z)/np.size(X,0))
        #print("accuracy= %4.2f %%" % accuracy)
        #ePochArray=np.append(ePochArray,accuracy)
    
    meanEpochArray=np.mean(ePochArray)
    stdEpochArray=np.std(ePochArray)

    if meanEpochArray > best_accuracy:
        best_accuracy = meanEpochArray
        best_combo = combo
        best_fNames = fNames
print("\n" + "="*50)
print(f"ΚΑΛΥΤΕΡΟΣ ΣΥΝΔΥΑΣΜΟΣ: {list(best_fNames)} με μέση ακρίβεια: {best_accuracy:4.2f}%")
print("="*50)
indx = list(best_combo)
X = X_all[:, indx]
fNames = fNames_all[indx]
(Xnew, yNew_plot, yNew_unsorted, clusters, Alg) = clusteringAlgorithms(X, y_all, chooseClustering, n_clusters)
if(len(fNames)==2):    
    fz=12;plt.figure(figsize=(fz,0.5*fz));
    #-------------Plot original data scatter  ----------------------
    plt.subplot(1,2,1)
    Title='data scatter diagram'
    plot2dClusterScatterDiagram(X,y_all,Title,fNames)
    #-------------Plot scatter of classes    -------------------
    plt.subplot(1,2,2)
    Title="Cluster-Scatters, algorithm: "+clusterAlgorNames[chooseClustering]
    plot2dClusterScatterDiagram(Xnew,yNew_plot,Title,fNames)
    
    plt.show()
#Calculate % accuracy of Clustering prediction 
    


