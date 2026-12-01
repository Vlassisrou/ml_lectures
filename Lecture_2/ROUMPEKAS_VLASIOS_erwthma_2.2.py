import numpy as np
import moduleUtils as U
import pandas as pd
#----------------------------------------------------------------
def loadData(dataChoice):
    #READ DATA
    # https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.html
    import csv
    path=""
    fileNames=['Breast_Cancer_proteom_1.csv',
        'Breast_Cancer_proteom_2.csv',
        'Leukemia.csv',
        'Glaucoma.csv']

    fileName=path+fileNames[dataChoice]
    import pandas
    df = pandas.read_csv(fileName)
    df=df.dropna() #deletes samples with NaN values   
        
    fNames=df.columns
    fNames=np.asarray(fNames)
    
    X=df.values
    # print(X)
    X=np.asarray(X)
    ic1=0;ic2=0;y=[]
    
    if (dataChoice==0 or dataChoice==1 or dataChoice==2):
        for i in range(np.size(X,0)):
            if(df.iat[i,0]==df.iat[0,0]):
                ic1=ic1+1
                y=np.append(y,0)
            else:
                ic2=ic2+1
                y=np.append(y,1)
        X=X[:,1:len(fNames)]        
        fNames=fNames[1:len(fNames)]        
    elif(dataChoice==3):     
        for i in range(np.size(X,0)):
            if(df.iat[i,len(fNames)-1]=="normal"):
                ic1=ic1+1
                y=np.append(y,0)
            else:
                ic2=ic2+1
                y=np.append(y,1)
        X=X[:,0:len(fNames)-1]
        fNames=fNames[0:len(fNames)-1]
    elif(dataChoice==4):     
        for i in range(np.size(X,0)):
            if(df.iat[i,len(fNames)-1]=="benign"):
                ic1=ic1+1
                y=np.append(y,0)
            else:
                ic2=ic2+1
                y=np.append(y,1)
        X=X[:,1:len(fNames)-1]     
        fNames=fNames[1:len(fNames)-1]
    return(X,y,fNames)
#------------------------------------------------------------------------ 

    

def MDC_sklearn(X_train,y_train,X_test):
    from sklearn.neighbors import NearestCentroid
    MDCmodel = NearestCentroid()
    MDCmodel.fit(X_train,y_train)
    classified= MDCmodel.predict(X_test)
    return(classified)
# ----------------------------------------------------------------
def KNN_sklearn(X_train,y_train,X_test,K):
    from sklearn.neighbors import KNeighborsClassifier
    KNNmodel = KNeighborsClassifier(n_neighbors=K)
    KNNmodel.fit(X_train,y_train)
    classified= KNNmodel.predict(X_test)
    return(classified)
# ----------------------------------------------------------------
def Bayesian_sklearn(X_train,y_train,X_test):
    from sklearn.naive_bayes import GaussianNB
    Baysmodel = GaussianNB()
    Baysmodel.fit(X_train,y_train)
    classified=Baysmodel.predict(X_test)
    return(classified)
# ----------------------------------------------------------------
def LDA_sklearn(X_train,y_train,X_test):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    LDAmodel = LinearDiscriminantAnalysis()
    LDAmodel.fit(X_train,y_train)
    classified= LDAmodel.predict(X_test)    
    return (classified)
# ----------------------------------------------------------------
def LogReg_sklearn(X_train,y_train,X_test):
    from sklearn.linear_model import LogisticRegression
    LogRegmodel = LogisticRegression(class_weight='balanced')
    LogRegmodel.fit(X_train,y_train)
    classified= LogRegmodel.predict(X_test)    
    return (classified)



#---------------------------------------------------------
import sys
def RETURN():
    sys.exit()
# -------------- MAIN PROGRAM ------------------------------
U.cls()
classifierNames=["MDC","KNN","Bayesian","LDA","LogReg"] 
fileNames=['0. Breast_Cancer_proteom_1.csv',
'1. Breast_Cancer_proteom_2.csv',
'2. Leukemia.csv',
'3. Glaucoma.csv',
]

clChoice=3;#choose classifier (0: MDC , 1:KNN, 2:Bayesian, 3:LDA, 4:LogReg
dataChoice=1;#choose data

(X,y,fNames)=loadData(dataChoice)
   
#2. Classify
#2.1. determine desired features. max=1/3 of members of smallest class
nFeats=np.size(X,1)
nClasses=int(np.max(y)+1)
SUM=np.zeros(nClasses)
for i in range(nClasses):
    SUM[i]=np.sum(y==i)
print("class members:",end='');print(SUM) 
minClass=np.min(SUM)   
desiredFeatures=int(np.round(minClass/3))
if(desiredFeatures>len(fNames)):
    desiredFeatures=int(np.round(len(fNames)/3))
print("1/3 of smallest class gives max number\nof allowed features= %d"
      % desiredFeatures)
if(desiredFeatures>8):
      desiredFeatures=8
#2.2. for increasing number of features, up to max allowed, classify samples    
maxAccuracy=0;
for iFeats in range(2,desiredFeatures):
    X_train=X[:,0:iFeats]
    print('\n*****no of features:',np.size(X_train,1))
    y_train=y
    y_test=[]
    
    for i in range(np.size(X,0)):
        X_test=X[i,0:iFeats]
        X_test=X_test.reshape(1,-1)
        if (clChoice==0):
            classified=MDC_sklearn(X_train, y_train, X_test)
        elif(clChoice==1):
            K=3
            classified=KNN_sklearn(X_train, y_train, X_test, K)
        elif(clChoice==2):
            classified=Bayesian_sklearn(X_train,y_train,X_test)
        elif(clChoice==3):
            classified=LDA_sklearn(X_train,y_train,X_test)
        elif(clChoice==4):
            classified=LogReg_sklearn(X_train,y_train,X_test)
        y_test.append(classified)
    
    #3. Calculate accuracy
    y_test=np.asarray(y_test);
    y_test=y_test.reshape(1,-1)    
    
    z=y_train-y_test
    accuracy=np.sum(z==0)
    if(accuracy>maxAccuracy):
        print("\n\n------------%s CLASSIFICATION RESULTS for %d features -----------------" % (classifierNames[clChoice],iFeats))
        maxAccuracy=accuracy
        percAccuracy=100*accuracy/len(X)
        print("Data used: %s "% fileNames[dataChoice])
        print("classifier used: %s" % classifierNames[clChoice])
        print("\nNumber of features used: %d" % iFeats);
        print("feature Names: ",end='');print(fNames[:iFeats])
        print("\ncorrectly classified samples: %4d out of %4d samples" % (accuracy,len(X)));
        print("percent Accuracy: %4.2f%%"% percAccuracy)


    best_featCombs = list(range(iFeats))  # Αποθηκεύει τους δείκτες [0, 1, ...]

    percAccuracy = 100 * accuracy / len(X)
    print("Data used: %s " % fileNames[dataChoice])
    print("classifier used: %s" % classifierNames[clChoice])
    print("\nNumber of features used: %d" % iFeats)
    print("feature Names: ", end="")
    print(fNames[:iFeats])
    print(
        "\ncorrectly classified samples: %4d out of %4d samples"
        % (accuracy, len(X))
    )
    print("percent Accuracy: %4.2f%%" % percAccuracy)


if len(best_featCombs) == 2:
  fz = 12
  plt.figure(figsize=(fz, 0.5 * fz))

  # ------------- Plot original data scatter ----------------------
  Title = "scatter diagram"
  U.plot2dClusterScatterDiagram(X_train, y_train, Title, fNames[best_featCombs])
  print("\nFeatures used in plot:", fNames[best_featCombs])
  plt.show()