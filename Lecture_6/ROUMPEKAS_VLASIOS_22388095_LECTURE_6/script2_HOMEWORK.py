
import numpy as np

import matplotlib.pyplot as plt
#------------------------------------------------------------------

from numpy import where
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


#-------------------------------------------------------------------
def formFakeData(NumberofData,nClasses,nFeats,dist):#====form fake data============ 
        
    Ndata=[];mu_s=[];sigmas_s=[]
    for i in range(nClasses):
        Ndata=np.append(Ndata,NumberofData)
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
#------------------------------------------------------------------
def my_nchoosek(nFeats, nCombs):
    from itertools import combinations
    x = list(range(0, nFeats))
    x = np.asarray(x, int)
    L = [c for c in combinations(x, nCombs)]
    return L
#------------------------MAIN PROGRAM - SCRIPT 2-------------------
#------------------------------------------------------------------
import moduleUtils as U
U.cls()

nClasses=2 #desired classes of fake data
nFeats=4 #desired features of fake data
dist=.5 #between classes distance *******************
numberOfFakeDataPerClass=200
(X,y,fNames)=formFakeData(numberOfFakeDataPerClass,nClasses,nFeats,dist)

X=np.asarray(X);y=np.asarray(y)
fNames=np.asarray(fNames)

L = my_nchoosek(nFeats, 2)

from sklearn.model_selection import train_test_split
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from sklearn import preprocessing

# (X,y,fNames)=loadData()
print(X.shape);print(y.shape)

print(type(y))

N=np.int32(np.size(X,0))
# split into train and test datasets

bestAccuracy = 0
bestCombination = None

results = []
nFeats=np.size(X,1)
for i in range(len(L)):
    
    print("Combination:", fNames[list(L[i])])

    # Select two features
    Xnew = X[:, L[i]]
    (xTrain, xTest, yTrain, yTest) = train_test_split(Xnew, y, test_size=0.33)
    print(type(yTrain))

    print(xTrain.shape, xTest.shape, yTrain.shape, yTest.shape)
  
    print(yTrain[0:10])
    MLP = Sequential()
    MLP.add(Dense(nFeats*6, activation='relu', kernel_initializer='he_normal', input_shape=(2,)))

    MLP.add(Dense(nClasses, activation='softmax'))
    # # compile the model
    MLP.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    MLP.fit(xTrain, yTrain, epochs=150, batch_size=32, verbose=2)

    (_,accuracy) = MLP.evaluate(xTest, yTest, verbose=2) 
    print('Test Accuracy: %.2f %%' % (100*accuracy))
    
    if accuracy > bestAccuracy:

        bestAccuracy = accuracy
        bestCombination = L[i]

bestNames = fNames[list(bestCombination)]

print("\nBest combination:", bestNames)
bestAccuracy=100*bestAccuracy
print("Best accuracy: %.2f%%" %bestAccuracy)

Xbest = X[:, list(bestCombination)]

fz=12;plt.figure(figsize=(fz,0.9*fz));
#-------------Plot original data scatter  ----------------------
ttext="scatter diagram of 2 features "+"between classes distance %4.2f" % (dist)+", MLP accuracy= %4.2f %%" % (bestAccuracy)
Title=ttext
plot2dClusterScatterDiagram(Xbest,y,Title,bestNames)
plt.show()