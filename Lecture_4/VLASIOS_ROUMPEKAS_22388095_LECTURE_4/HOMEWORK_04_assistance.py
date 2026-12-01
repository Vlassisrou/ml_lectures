# -*- coding: utf-8 -*-
"""
Created on Mon Dec 13 15:32:02 2021

@author: medisp-2
"""

#LECTURE 7 HOMEWORK SOLUTION ASSISTANCE
import numpy as np
import matplotlib.pyplot as plt
import moduleUtils as U
import numpy as np
import scipy as sc


#CLASSIFIERS
# -------------------------------------------------------------------
def classifierChoice(X_train, X_test, y_train, y_test, clChoice):
    if (clChoice == 0):
        from sklearn.neighbors import NearestCentroid
        clf = NearestCentroid()
        clf.fit(X_train, y_train)
        K = clf.predict(X_test)

    elif (clChoice == 1):
        C = 3
        from sklearn.neighbors import KNeighborsClassifier
        clf = KNeighborsClassifier(n_neighbors=C)
        clf.fit(X_train, y_train)
        K = clf.predict(X_test)

    elif (clChoice == 2):
        from sklearn.naive_bayes import GaussianNB
        clf = GaussianNB()
        clf.fit(X_train, y_train)
        K = clf.predict(X_test)

    elif (clChoice == 3):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        clf = LinearDiscriminantAnalysis()
        clf.fit(X_train, y_train)
        K = clf.predict(X_test)

    elif (clChoice == 4):
        from sklearn.linear_model import LogisticRegression
        clf = clf = LogisticRegression()
        clf.fit(X_train, y_train)
        K = clf.predict(X_test)

    elif (clChoice == 5):
        from sklearn.linear_model import Perceptron
        clf = Perceptron(tol=1e-3, random_state=0)
        clf.fit(X_train, y_train)
        K = clf.predict(X_test)

    elif (clChoice == 6):
        nFeats=len(X_train)
        from sklearn.neural_network import MLPClassifier
        clf = MLPClassifier(solver='lbfgs', alpha=1e-5,
                            hidden_layer_sizes=(nFeats * 2, 2),
                            random_state=1)

        clf.fit(X_train, y_train)
        K = clf.predict(X_test)

    elif (clChoice == 7):
        from sklearn.svm import LinearSVC
        clf = LinearSVC()
        clf.fit(X_train, y_train)
        K = clf.predict(X_test)

    elif (clChoice == 8):
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(n_estimators=10)
        clf.fit(X_train, y_train)
        K = clf.predict(X_test)

    elif (clChoice == 9):
        from sklearn.tree import DecisionTreeClassifier  # Import Decision Tree Classifier
        clf = DecisionTreeClassifier()
        clf.fit(X_train, y_train)
        K = clf.predict(X_test)
    return (K)
# ---------------------------------------------------------------
def my_nchoosek(nFeats, nCombs):
    from itertools import combinations
    x = list(range(0, nFeats))
    x = np.asarray(x, int)
    #    L=combs(x)
    L = [c for i in range(nCombs + 1) for c in combinations(x, i)]
    return (L)
#--------------------------------------------------------------------

# EVALUATION
#--------------------------------------------------------------------
def LOOEvaluation(X,y,clChoice):
     from sklearn.model_selection import LeaveOneOut
     loo=LeaveOneOut()
     Z=loo.split(X)
     nClasses=np.max(y)+1
     TT=np.zeros((nClasses,nClasses),int);
     y=np.asarray(y);
     for i in Z:
         X_train=X[i[0]];y_train=y[i[0]]
     
         X_test=X[i[1]];y_test=y[i[1]];
         K=classifierChoice(X_train, X_test, y_train, y_test,clChoice)
         for k in range(len(K)):
             ii=y_test[k];jj=K[k];
             TT[ii,jj]=TT[ii,jj]+1
     return(TT)

#----------------------------------------------------------------------
def K_FOLD_Evaluation (X,y,clChoice,nFolds):
    from sklearn.model_selection import KFold
    
    kf = KFold(n_splits=nFolds,shuffle=True)
    Z=kf.split(X)
    nClasses=np.max(y)+1
    TT=np.zeros((nClasses,nClasses),int)
 
    for i in Z:
        X_train=X[i[0]];y_train=y[i[0]]
        X_test=X[i[1]];y_test=y[i[1]];
        K=classifierChoice(X_train, X_test, y_train, y_test,clChoice)
        
        for k in range(len(K)):
            ii=y_test[k];jj=K[k];
            TT[ii,jj]=TT[ii,jj]+1
    return(TT)

#---------------------------------------------------------------
def HoldOutEvaluation(X,y,clChoice,epochs):
    nClasses=np.max(y)+1
    TT=np.zeros((nClasses,nClasses),int) #for maxL+1 classes
    from sklearn.model_selection import train_test_split
    for iEpochs in range(epochs):
        (X_train, X_test, y_train, y_test) = train_test_split(X,y,test_size=0.4)
        K=classifierChoice(X_train, X_test, y_train, y_test,clChoice)
        for k in range(len(K)):
            ii=y_test[k];
            jj=K[k];
            TT[ii,jj]=TT[ii,jj]+1
    return(TT)


#---------------------------------------------------------------             
def printAccuracies(TT, fNames, classifierName,evalChoice):
    print("for features: ", end='')
    print(fNames)
    if(evalChoice == 0 or evalChoice== 2 ):
        print("Truth Table:")
        print(TT)
    sens = 100 * (TT[0, 0] / (TT[0, 0] + TT[0, 1]))
    spec = 100 * (TT[1, 1] / (TT[1, 0] + TT[1, 1]))
    accuracy = 100 * (TT[0, 0] + TT[1, 1]) / np.sum(TT)

    print(" % ACCURACIES: ")
    print("sensitivity: %4.2f " % sens)
    print("specificity: %4.2f " % spec)
    print("accuracy: %4.2f " % accuracy)
# -------------------------------------------------------------------

#FILTERS 
# ------------------------------------------------------------
def signTestRanking(class1, class2, fNames, Crit, pValue):
    # 1. Apply significance tests
    from scipy import stats
    nFeats = np.size(class1, 1)
    P = np.zeros(nFeats, float)
    for iFeats in range(nFeats):
        X = class1[:, iFeats]
        Y = class2[:, iFeats]
        if (Crit == 0):
            (Criterion, p) = sc.stats.ttest_ind(X, Y, equal_var=False)
        elif (Crit == 1):
            (Criterion, p) = sc.stats.mannwhitneyu(X, Y, alternative='two-sided')  # wilcoxon for unequal vectors
        P[iFeats] = p
    # 1. ===========Sort features by P significance ====================
    RANK = P
    z1 = np.argsort(RANK)  # find indices of ascending ranking
    z1 = (np.asarray(z1, int))  # turn to np array

    # 2. retain features with desired p<=pValue
    ic = 0
    for x in range(nFeats):
        if (P[z1[x]] <= pValue):
            ic = ic + 1
    z1 = z1[0:ic]
    # print(z1)
    class1 = class1[:, z1]
    #    print(class1)
    class2 = class2[:, z1]
    #    print(class2)
    fNames = np.asarray(fNames)
    fNames = fNames[z1]
   
    return (class1, class2, fNames)

#--------------------------------------------------------------------------
def corr_Ranking(class1, class2, fNames, corrValue):
    import pandas as pd
    nFeats = np.size(class1, 1)
    combinedClasses = np.concatenate((class1, class2), axis=0)
    df = pd.DataFrame(data=combinedClasses)
    # 1.-----------Get crosscorrelation coeffs -----------------------------
    z = df.corr()
    z = np.asarray(z, float)
    corrArray = np.zeros(nFeats, float)
    for j in range(nFeats):
        for i in range(nFeats):
            if (np.abs(z[j, i]) != 1):
                corrArray[j] = corrArray[j] + np.abs(z[j, i])
    corrArray = corrArray / (nFeats - 1)
    print("===========crossCorrelation ====================")
    print(corrArray)
    corr1 = np.argsort(corrArray)
    print("ranked correlation Indices", end='')
    print(corr1)

    # 2. retain features with desired correlation <=corrValue
    ic = 0
    for x in range(nFeats):
        if (corrArray[corr1[x]] <= corrValue):
            ic = ic + 1
    print("ic: ", end='')
    print(ic)
    z1 = corr1[0:ic]
    print("feature indices with correlation <=corrValue:  ", end='')
    print(z1)
    class1 = class1[:, z1]
    #    print(class1)
    class2 = class2[:, z1]
    fNames = np.asarray(fNames)
    fNames = fNames[z1]
    print("rankedFeatures_corrValues: ", end="")
    print(corrArray[z1])
    print("rankedFeatNames: ", end="")
    print(fNames)
    return (class1, class2, fNames)


# --------------------------------------------------------------------------
def PCA_Ranking(class1, class2, desVar):
    from sklearn.decomposition import PCA
    nPattClass1 = np.size(class1, 0)
    nPattClass2 = np.size(class2, 0)
    nFeats = np.size(class1, 1)
    combinedClasses = np.concatenate((class1, class2), axis=0)
    t=min(np.size(combinedClasses,0),np.size(combinedClasses,1))
    combinedClasses=combinedClasses[:,0:t]
    nFeats=np.size(combinedClasses,1)
    
    # feature extraction
    n_components = nFeats
    pca = PCA(n_components)
    fit = pca.fit(combinedClasses)
    Z = fit.explained_variance_ratio_
    print("Explained Variance: %s" % Z)
    Z = np.asarray(Z, float)
    sum = 0
    ic = 0
    for i in range(len(Z)):
        sum = sum + Z[i]
        ic = ic + 1
        if (sum > desVar):
            break
    print(ic)
    sortedFeatureData = pca.transform(combinedClasses)
    class1 = sortedFeatureData[0:nPattClass1, 0:ic]
    class2 = sortedFeatureData[nPattClass1:nPattClass1 + nPattClass2, 0:ic]
    #    print("\n")
    #    print(class1)
    #    print(class2)

    fNames = ["" for x in range(ic)]
    for i in range(ic):
        fNames[i] = "PCA" + str(i)
    #    print(fNames)
    fNames = np.asarray(fNames)
    return (class1, class2, fNames)

#--------------------------------------------------------------------------
def mixedCriterion_Ranking(class1, class2, fNames, sigTest):
    import pandas as pd
    nFeats = np.size(class1, 1)
    nPattClass1 = np.size(class1, 0)
    nPattClass2 = np.size(class2, 0)
    combinedClasses = np.concatenate((class1, class2), axis=0)
    df = pd.DataFrame(data=combinedClasses)
    # -----------Get crosscorrelation coeffs -----------------------------
    z = df.corr()
    z = np.asarray(z, float)
    corrArray = np.zeros(nFeats, float)
    for j in range(nFeats):
        for i in range(nFeats):
            if (np.abs(z[j, i]) != 1):
                corrArray[j] = corrArray[j] + np.abs(z[j, i])
    corrArray = corrArray / (nFeats - 1)

    # ----------------------  get significance test ranking -------------
    import scipy as sc
    from scipy import stats
    Wp = np.zeros(nFeats, float)
    P = np.zeros(nFeats, float)
    for iFeats in range(nFeats):
        X = combinedClasses[0:nPattClass1, iFeats]
        Y = combinedClasses[nPattClass1:nPattClass1 + nPattClass2, iFeats]
        if (sigTest == 0):
            (Wtest, p) = sc.stats.ttest_ind(X, Y, equal_var=False)
        elif (sigTest == 1):
            (Wtest, p) = sc.stats.mannwhitneyu(X, Y, alternative='two-sided')  # wilcoxon for unequal vectors
        Wp[iFeats] = np.abs(Wtest)
        P[iFeats] = p
    RANK = np.zeros(nFeats, float)
    ALPHA = 0.5
    for iFeats in range(nFeats):
        RANK[iFeats] = Wp[iFeats] * (1 - ALPHA * corrArray[iFeats])

    #    print("===========Criterion====================")
    z1 = np.argsort(RANK)
    sortedFeatureData = combinedClasses[:, z1[::-1]]  # reverse order to descending order
    fNames = fNames[z1[::-1]]
    class1 = sortedFeatureData[0:nPattClass1, :]
    class2 = sortedFeatureData[nPattClass1:nPattClass1 + nPattClass2, :]

    return (class1, class2, fNames)
    
# -------------------------------------------------------------------------
def RFE_wrapper(class1, class2, fNames, classif):
    # RFE with LogReg
    from sklearn.feature_selection import RFE
    from sklearn.linear_model import LogisticRegression

    nFeats = np.size(class1, 1)
    nPattClass1 = np.size(class1, 0)
    nPattClass2 = np.size(class2, 0)
    combinedClasses = np.concatenate((class1, class2), axis=0)
    combinedClassesLabels = np.concatenate((np.zeros(nPattClass1, int),
                                                np.ones(nPattClass2, int)), axis=0)
    
    # feature extraction

    if (classif == 0):
        model = LogisticRegression(solver='lbfgs')
    elif (classif == 1):
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor()
    elif (classif == 2):
        from sklearn.ensemble import ExtraTreesClassifier
        model = ExtraTreesClassifier(n_estimators=20)

    elif (classif == 3):
        from sklearn.tree import DecisionTreeRegressor
        model = DecisionTreeRegressor(max_leaf_nodes=20)
    

    rfe = RFE(model)# have to update the sklearn library
    fit = rfe.fit(combinedClasses, combinedClassesLabels)
    print("Num Features: %d" % fit.n_features_)
    print("Selected Features: %s" % fit.support_)
    print("Feature Ranking: %s" % fit.ranking_)
    z = fit.ranking_

    indx=[]
    for i in range(nFeats):
        if (int(z[i]) == 1):
            indx.append(i)
    indx=np.asarray(indx,int)        
        
    print("selected-feature indices: ", end='')
    print(indx, end='')
    print("\n. Selected feature names:  ", end='')
    print(fNames[indx])
    sortedFeatureData = combinedClasses[:, indx]
    #    print(sortedFeatureData)
    class1 = sortedFeatureData[0:nPattClass1, :]
    class2 = sortedFeatureData[nPattClass1:nPattClass1 + nPattClass2, :]
    fNames = fNames[indx]
    return (class1, class2, fNames)

#----------------------------------------------------------------
def loadData(dataChoice):
    #READ DATA
    # https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.html
    import csv
    path=""
    fileNames=['Breast_Cancer_proteom_1.csv','Breast_Cancer_proteom_2.csv',
        'Leukemia.csv','Glaucoma.csv',"Breast_Cancer.csv"]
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



   # ------------------------------------------------
def scatterDiagrams2d(class1, class2, fNames, maxAcc, classifierName ):
    ##pl=ot

    fz = 6
    plt.figure(figsize=(fz, fz))
    plt.plot(class1[:, 0], class1[:, 1], 'o', color='b')
    plt.plot(class2[:, 0], class2[:, 1], 'x', color='r')
    plt.grid()
    plt.legend(('class1', 'class2', 'misClassified'), loc='best')
    plt.xlabel(fNames[0])
    plt.ylabel(fNames[1])
    plt.title('Scatter diagram of : ' + fNames[0] + ' Vs ' + fNames[1] +"\n"+
              'classifier: ' + classifierName + ' accuracy: ' +
              str("%4.2f %%" % maxAcc))
    plt.show()
   
   # ----------------------------------------------------------------
def scatterDiagrams3d(class1, class2, fNames, maxAcc, classifierName):
    from mpl_toolkits.mplot3d import Axes3D
    import matplotlib.pyplot as plt

    fz = 10
    plt.figure(figsize=(fz, fz))

    x = class1[:, 0]
    y = class1[:, 1]
    z = class1[:, 2]

    ax = plt.axes(projection='3d')
    ax.scatter(x, y, z, c='r', marker='x', s=50, alpha=1)

    x = class2[:, 0]
    y = class2[:, 1]
    z = class2[:, 2]
    ax.scatter(x, y, z, c='b', marker='o', s=50, alpha=1)
    ax.set_xlabel(fNames[0])
    ax.set_ylabel(fNames[1])
    ax.set_zlabel(fNames[2])
    ax.set_title(fNames[0] + ' Vs ' + fNames[1] + ' Vs ' + fNames[2] +
                 '\n' + ' classifier: ' + classifierName + ' accuracy: ' +
                 str("%4.2f %%" % maxAcc))
    ax.legend(('class1', 'class2', 'misClassified'), loc=1)
    plt.show()
#========================================================
#=====================MAIN PROGRAM=======================
#========================================================

import moduleUtils as U
U.cls()

fileNames=['0. Breast_Cancer_proteom_1.csv',
'1. Breast_Cancer_proteom_2.csv',
'2. Leukemia.csv']
namesOfClassifiers = ['0:MDC classifier', '1:KNN classifier', '2:Bayesian classifier',
                      '3:LDA classifier', '4:LogReg classifier', 
                      '5:PERCEPTRON_classifier', '6:MLP_classifier', '7:SVM_classifier',
                      '8:RandomForest_classifier', '9:CART_classifier']

FEAT_REDUCTION_METHOD = ['0:signTestRanking', '1:correlation ranking', '2:Mixed criterion ranking',
                      '3:PCA ranking','4:RFE ranking']

EVALUATION_METHOD = ['LOO_evaluation', 'BOOTSTRAP_evaluation', 'K_FOLD_evaluation',
                      'HoldOut_Evaluation']

#**********************************************************************
print("CLASSIFIERS: \n"  
    "0:MDC classifier \n"
    "1:KNN classifier \n"
    "2:Bayesian classifier \n"
    "3:LDA classifier \n"
    "4:LogReg classifier \n"
    "5:PERCEPTRON_classifier \n"
    "6:MLP_classifier \n"
    "7:SVM_classifier \n"
    "8:RandomForest_classifier \n"
    "9:CART_classifier: \n")
clChoice = int(input("CHOOSE A CLASSIFIER: "))
clChoice=9;#choose classifier 
print("DATA FOLDERS: \n"
    "0. Breast_Cancer_proteom_1.csv \n",
    "1. Breast_Cancer_proteom_2.csv \n",
    "2. Leukemia.csv \n",
    "3. Glaucoma.csv \n")
data_choice=int(input("CHOOSE A FOLDER: "))#choose data
print("FEATURE REDUCTION METHOD: \n"
      "0:signTestRanking \n"
      "1:correlation ranking \n"
      "2:Mixed criterion ranking \n"
      "3:PCA ranking \n"
      "4:RFE ranking \n")
chooseFeatReductionMethod = int(input("CHOOSE A FEATURE REDUCTION METHOD: ")) #choose feature reduction method
print("EVALUATION METHOD: \n"
      "0:LOO_evaluation \n"
      "1:K_FOLD_evaluation \n"
      "2:HoldOut_Evaluation \n")
evaluation_method = int(input("CHOOSE AN EVALUATION METHOD: "))
#*********************************************************************


(X,y,fNames)=loadData(data_choice)

from sklearn import preprocessing
X=preprocessing.normalize(X,axis=0)

def split_classes(X,y):
    class1=X[y==0]
    class2=X[y==1]
    return(class1,class2)    
    
(class1,class2)=split_classes(X,y)
print(np.shape(class1))
print(np.shape(class2))

class1 = np.asarray(class1, dtype=float)
class2 = np.asarray(class2, dtype=float)
nFeats = np.size(class1, 1)
fNames = np.asarray(fNames)



desiredFeatures=5


if (chooseFeatReductionMethod == 0):  # Significance Test ranking only
    chooseSignTest = 0  # 0: ttest, 1:wilkcoxon test
    pValue = 0.05  # reduce features by smallest p
    (class1, class2, fNames) = signTestRanking(class1, class2, fNames, chooseSignTest, pValue)
    
elif (chooseFeatReductionMethod == 1):  # correlation ranking
    corrValue = 0.5  # select features by smallest correlation
    (class1, class2, fNames) = corr_Ranking(class1, class2, fNames, corrValue)
    print("correlation Ranking")

elif (chooseFeatReductionMethod == 2):  # Mixed criterion (correlation+signif. test)
    significanceTest = 0  # 0: ttest, 1:wilkcoxon test : rank all features by larger mixed criterion
    (class1, class2, fNames) = mixedCriterion_Ranking(class1, class2, fNames, significanceTest)
    print("Mixed Criterion Ranking")

elif (chooseFeatReductionMethod == 3):  # PCA ranking
    desiredVariancePercentage = 0.8  # reduce features by retaining those with
    # sum of variances up to desiredVariancePercentage
    (class1, class2, fNames) = PCA_Ranking(class1, class2, desiredVariancePercentage)
    print("PCA Ranking")

elif (chooseFeatReductionMethod == 4):  # RFE wrapper
    classif = 3  # 0: for logistic regressor 1:for RF regressor 2:ExtraTreesClassifier
    # 3.DecisionTreeRegressor
    (class1, class2, fNames) = RFE_wrapper(class1, class2, fNames, classif)
    print("RFE_wrapper")


if(np.size(class1,1)>=desiredFeatures):
    class1=class1[:,0:desiredFeatures]
    class2=class2[:,0:desiredFeatures]
    fNames=fNames[0:desiredFeatures]
    nFeats=desiredFeatures

nFeats=np.size(class1,1);
print(nFeats)
# U.RETURN()
 

nPattClass1 = np.size(class1, 0)
nPattClass2 = np.size(class2, 0)
nCombs = nFeats  # nCombs between 2 and nFeats
L = my_nchoosek(nFeats, nCombs)
L1 =np.asarray( L[nFeats + 1:len(L)],dtype=object)
t1 = U.tic()
bestFeatures = []
maxAccuracy = 0
bestTT = np.zeros((2, 2), int)  # for 2 classes
combinedClassesLabels = np.concatenate((np.zeros(nPattClass1, int),

                                        np.ones(nPattClass2, int)), axis=0)

print(L1)
# U.RETURN()
for iCombs in range(len(L1)):
    cl1 = class1[:, L1[iCombs]]
    cl2 = class2[:, L1[iCombs]]
    feats = L1[iCombs]
    feats = np.asarray(feats)
    

    combinedClasses = np.concatenate((cl1, cl2), axis=0)
    nPattCombinedClasses = np.size(combinedClasses, 0)
    
    if (evaluation_method==0):
        truthTable = LOOEvaluation(combinedClasses, combinedClassesLabels, clChoice)
    elif (evaluation_method == 1):
            truthTable = K_FOLD_Evaluation(
                combinedClasses, combinedClassesLabels, clChoice, 3)
    elif (evaluation_method == 2):
        truthTable = HoldOutEvaluation(
            combinedClasses, combinedClassesLabels, clChoice, epochs=100)
    accuracy = 100 * (truthTable[0, 0] + truthTable[1, 1]) / np.sum(truthTable)
    
    if (accuracy > maxAccuracy):
        maxAccuracy = accuracy
        bestFeatures = feats
        bestTT = truthTable
        classifierName = namesOfClassifiers[clChoice]
        evaluation_name= EVALUATION_METHOD[evaluation_method]
        printAccuracies(truthTable, fNames[feats], classifierName,evaluation_method)
        print('classifier used: %s' % namesOfClassifiers[clChoice])
        print("evaluation method: ",EVALUATION_METHOD[evaluation_method])
        if (len(feats) == 2):
            scatterDiagrams2d(cl1, cl2, fNames[feats], accuracy, classifierName)
        elif (len(feats) == 3):
            scatterDiagrams3d(cl1, cl2, fNames[feats], accuracy, classifierName)
            
            
            #********** have to auc ROC curves for more than 3 features****      
        if(maxAccuracy==100):
            break;
        print("=================================================")            
    

print("FINAL: BEST RESULTS")
cl1 = class1[:, bestFeatures]
cl2 = class2[:, bestFeatures]
fN = fNames[bestFeatures]
nClassif = namesOfClassifiers[clChoice]
printAccuracies(bestTT, fN, nClassif,evaluation_method)
print('classifier used: %s' % namesOfClassifiers[clChoice])
print("evaluation method: ",EVALUATION_METHOD[evaluation_method])
if (len(bestFeatures) == 2):
    scatterDiagrams2d(cl1, cl2, fN, maxAccuracy, nClassif)
elif (len(bestFeatures) == 3):
    scatterDiagrams3d(cl1, cl2, fN, maxAccuracy, nClassif)
elif (len(bestFeatures) > 3):
    from moduleUtils import plotRocCurve
    plotRocCurve(combinedClasses[:, bestFeatures],combinedClassesLabels,clChoice,nClassif)
plt.show()
U.toc(t1, namesOfClassifiers[clChoice])
   









 
