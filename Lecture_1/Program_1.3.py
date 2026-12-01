# -*- coding: utf-8 -*-
"""
Created on Tue Sep 15 12:11:24 2020

@author: medisp-2
"""

import numpy as np
# 3. ********* LOAD ACTUAL DATA ***************
import pandas as pd
def readXLSdata(fileName):
    df = pd.read_excel(fileName)
    fNames=df.columns
    class1=df._get_numeric_data()
    class1=np.asarray(class1)
    return(class1,fNames)
def loadData_ColonRectalCa():
    path="./Data/"
    fileName=path+"HG_x20.xls" #"HG_x5.xls"
    (class1,fNames)=readXLSdata(fileName)
    fileName=path+"LG_x20.xls"  #LG_x5.xls
    (class2,fNames)=readXLSdata(fileName)
    X=np.concatenate((class1, class2),axis=0)
    nPat1=np.size(class1,0);nPat2=np.size(class2,0);
    nPat1=np.size(class1,0);nPat2=np.size(class2,0);
    y=np.concatenate( (np.zeros(nPat1,int),np.ones(nPat2,int)),axis=0)
    xLabels=['High Grade CRC','Low Grade CRC']
    return(X,y,fNames,xLabels)
#-------------------------------------------------------
#--------------------MAIN CALLING PROGRAM --------------
#-------------------------------------------------------
#1. Load data    
(X,y,fNames,xLabels)=loadData_ColonRectalCa()

#2. Classify
from sklearn.neighbors import NearestCentroid
MDCmodel = NearestCentroid()
nFeats=np.size(X,1)
desiredFeatures=20 #nFeats
X_train=X[:,0:desiredFeatures]
y_train=y
y_test=[]
MDCmodel.fit(X_train,y_train)
for i in range(np.size(X,0)):
    X_test=X[i,0:desiredFeatures]
    # print(X_test)
    X_test=np.asarray(X_test)
    X_test=X_test.reshape(1,-1)
    classified= MDCmodel.predict(X_test)
    y_test.append(classified)
#3. Calculate accuracy
y_test=np.asarray(y_test);y_test=y_test.reshape(1,-1)    
z=y_train-y_test
accuracy=np.sum(z==0)
percAccuracy=100*accuracy/len(X)
print("correctly classified: %4d out of %4d" % (accuracy,len(X)));
print("percent Accuracy: %4.2f%%"% percAccuracy)

