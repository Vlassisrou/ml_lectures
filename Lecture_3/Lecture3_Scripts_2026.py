#------------------Lecture 3 scripts--------------

import numpy as np
import matplotlib.pyplot as plt
import moduleUtils as U

script=4 #1:3, 4-->used for Homework

if (script==1):

    def designNN(combinedClasses,combinedClassesLabels):
        
        nFeats=np.size(combinedClasses,1)    
        initialW=np.zeros(nFeats,float)
    #        sc.random.seed(0)#for producing same random sequence of weights
        for j in range(nFeats):
            sign=np.random.randn()                
            initialW[j]=sign*np.random.rand()
        c=0.5
        w=initialW
        nPatts=np.size(combinedClasses,0)
        nPeriods=100
        for periods in range(nPeriods):
            for i in range(nPatts):
                y=combinedClasses[i,:]
                value=np.dot(w,y)
                if(combinedClassesLabels[i]==1 and value<=0 ):#i.e. missclassified
                    w=w+c*y
                elif (combinedClassesLabels[i]==-1 and value>0 ):#i.e. missclassified
                    w=w-c*y
                else: 
                    w=w
                wend=w
        return(wend)                  
                                            
    #---------------------------------------------------------------------        
    def PERCEPTRONclassifier_2class(xPatt,class1,class2):
        classified=0
        nPattClass1=np.size(class1,0)
        nPattClass2=np.size(class2,0)
        combinedClassesLabels=np.concatenate( (np.ones(nPattClass1,int),
                                            -1*np.ones(nPattClass2,int)))
        combinedClasses=np.concatenate((class1,class2),axis=0)
        #add 1 at the end of combinedClasses to account for wn+1
        Ones=np.ones( (nPattClass1+nPattClass2),int)
        Ones=Ones.reshape(-1,1)
        combinedClasses=np.concatenate( (combinedClasses,Ones),axis=1)
        NNweights=designNN(combinedClasses,combinedClassesLabels)
        
        value=0;
        nFeats=len(xPatt)  
        for j in range(nFeats):
            value=value+xPatt[j]*NNweights[j]
        if (value>=0):
            classified=1
        else:
            classified=2
        return (classified)
    
    # -------------- MAIN PROGRAM ------------------------------
    import moduleUtils as U    
    U.cls()
    
    class1 = [[0, 3], [-1, 3], [-2, 3], [-3, 3], [-4, 3]]   # Let a 2 feature 5 patterns class1
    class2 = [[5, 5], [6, 5], [6, 6], [6, 7], [7, 5]]   # Let a 2 feature 5 patterns class2
    print(class1)
    print(class2)
    class1 = np.array(class1, float)
    class2 = np.array(class2, float)
    xPatt = [-3, 3]   # Let a 2 feature unknown vector

    
    classified = 0
    t1 = U.tic()
    
    classified =  PERCEPTRONclassifier_2class(xPatt, class1, class2)
    text=" PERCEPTRONclassifier_2class"
    
    print("pattern X= ", end='')
    print(xPatt, end='')
    print(" is classified to class %2d" % classified)
    print("classifier used: %s\n" % text) 
    U.toc(t1, 'classification')
    
    

elif (script==2):

    #-------------------------script 2-----------------
    
    # ==================================================
    def Perceptron_sklearn(X_train,y_train,X_test):
        from sklearn.linear_model import Perceptron
        clf = Perceptron(tol=1e-3, random_state=0)
        clf.fit(X_train,y_train)
        classified = clf.predict(X_test)    
        return (classified)
    
    # -------------- MAIN PROGRAM ------------------------------
    import moduleUtils as U
    U.cls()
    
    class1 = [[0, 3], [-1, 3], [-2, 3], [-3, 3], [-4, 3]]   # Let a 2 feature 5 patterns class1
    class2 = [[5, 5], [6, 5], [6, 6], [6, 7], [7, 5]]   # Let a 2 feature 5 patterns class2
    xPatt = [-3, 3]   # Let a 2 feature unknown vector
    class1=np.asarray(class1,float)
    class2=np.asarray(class2,float)
    xPatt = np.asarray(xPatt,float)
    classified = 0
    
    t1 = U.tic()
    N1=np.size(class1,0)
    N2=np.size(class2,0)
    X=np.concatenate((class1,class2),axis=0)
    y=np.concatenate( (np.zeros(N1,int),np.ones(N2,int)))
    xPatt=xPatt.reshape(1,-1)
    classified=Perceptron_sklearn(X,y,xPatt)
    classified=classified+1;
    text=" PERCEPTRON_sklearn"
    
    print("pattern X= ", end='')
    print(xPatt, end='')
    print(" is classified to class %2d" % classified[0])
    print("classifier used: %s\n" % text) 
    U.toc(t1, 'classification')
    

    
    
    
    

elif(script==3):
    import numpy as np
    import matplotlib.pyplot as plt
    #---------------------Script 2---------------------
    #===================================================
    def Perceptron_sklearn(X_train,y_train,X_test):
        from sklearn.linear_model import Perceptron
        clf = Perceptron(tol=1e-3, random_state=0)
        clf.fit(X_train,y_train)
        classified = clf.predict(X_test)    
        return (classified)
        #---------------------Script 3---------------------
    #===================================================
    def MLP_sklearn(X_train,y_train,X_test):
        import numpy as np
        nFeats=np.size(X_train,1)
        from sklearn.neural_network import MLPClassifier
        clf = MLPClassifier(solver='lbfgs', alpha=1e-5,max_iter=1000,
                                hidden_layer_sizes=(nFeats*2, 2), 
                                random_state=1)
    
        clf.fit(X_train,y_train)
        classified= clf.predict(X_test)    
        return (classified)

    #---------------------Script 4----------------------
    #========================================================
    def SVM_sklearn(X_train,y_train,X_test):
        from sklearn.svm import NuSVC
        clf = NuSVC(kernel='rbf',degree=3,class_weight='balanced')
        clf.fit(X_train,y_train)
        classified= clf.predict(X_test)    
        return (classified)
    
    #--------------------------Script 5--------------------
    #========================================================
    
    def RF_sklearn(X_train,y_train,X_test):
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(n_estimators=10)
        clf.fit(X_train,y_train)
        classified= clf.predict(X_test)    
        return (classified)
    
    def CART_sklearn(X_train,y_train,X_test):
        from sklearn.tree import DecisionTreeClassifier # Import Decision Tree Classifier
        clf = DecisionTreeClassifier(class_weight='balanced')
        clf.fit(X_train,y_train)
        classified= clf.predict(X_test)    
        return (classified)
    
    
    # -------------- MAIN PROGRAM ------------------------------
    U.cls()
    
    class1 = [[0, 3], [-1, 3], [-2, 3], [-3, 3], [-4, 3]]   # Let a 2 feature 5 patterns class1
    class2 = [[5, 5], [6, 5], [6, 6], [6, 7], [7, 5]]   # Let a 2 feature 5 patterns class2
    
    xPatt = [-3, 3]   # Let a 2 feature unknown vector
    class1=np.asarray(class1,float)
    class2=np.asarray(class2,float)
    xPatt = np.asarray(xPatt,float)
    classified = 0
    
    t1 = U.tic()
    N1=np.size(class1,0)
    N2=np.size(class2,0)
    X=np.concatenate((class1,class2),axis=0)
    y=np.concatenate( (np.zeros(N1,int),np.ones(N2,int)))
    xPatt=xPatt.reshape(1,-1)
    
    classyChoice=4 #0:4
    if(classyChoice==0):
        classified=Perceptron_sklearn(X,y,xPatt)
        text=" perceptron_sklearn"
    if(classyChoice==1):
        classified=MLP_sklearn(X,y,xPatt)
        text=" MLP_sklearn"
    elif (classyChoice==2):
        classified=SVM_sklearn(X,y,xPatt)
        text=" SVM_sklearn"
    elif (classyChoice==3):
        classified=RF_sklearn(X,y,xPatt)
        text=" RF_sklearn"
    elif (classyChoice==4):
        classified=CART_sklearn(X,y,xPatt)
        text=" CART_sklearn"
    classified=classified+1;
    
    
    print("pattern X= ", end='')
    print(xPatt, end='')
    print(" is classified to class %2d" % classified[0])
    print("classifier used: %s\n" % text) 
    U.toc(t1, 'classification')
    
    # input('PRESS ENTER TO CONTINUE')
    '''+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++'''

elif(script==4): #PART OF HOMEWORK
    print("Homework 3")
    import numpy as np
    import moduleUtils as U
    import pandas as pd


    from numpy import where
    def plot2d_ClusterScatterDiagram(X,y,Title,fNames,fz):
        plt.figure(figsize=(fz, fz))
        nClasses=int(max(y)+1)
        for iClass in range(nClasses):
            x= where(y == iClass)
            plt.scatter(X[x, 0], X[x, 1])
        plt.grid();plt.title(Title);
        plt.xlabel(fNames[0]);plt.ylabel(fNames[1])
        z=[]
        for i in range(nClasses):
            z=np.append(z,"class"+str(i+1))
        plt.legend(z,loc='best')
        plt.show()
        
    def plot3d_ClusterScatterDiagram(X,y,Title,fNames,fz):
        plt.figure(figsize=(fz, fz))
        from numpy import where
        nClasses=int(max(y)+1)
        ax = plt.axes(projection ="3d")
        for iClass in range(nClasses):
            x= where(y == iClass)
            ax.scatter(X[x, 0], X[x, 1],X[x,2])
        
        z=[]
        for i in range(nClasses):
            z=np.append(z,"class"+str(i+1))
        plt.legend(z,loc='best')
        plt.title(Title)
        plt.grid()
        ax.set_xlabel(fNames[0])
        ax.set_ylabel(fNames[1])
        ax.set_zlabel(fNames[2]) 
        plt.show()            

    def roc_curve(X_train,y_train,Title,model,fz):
        # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.plot_roc_curve.html
       
        plt.figure(figsize=(fz, fz))
        clf=model
        clf.fit(X_train, y_train)
        from sklearn import datasets, metrics, model_selection
        X_tr, X_tst, y_tr, y_tst = model_selection.train_test_split(X_train, y_train, test_size=0.5, random_state=2)
        #********** IF ERROR THEN GO TO ANACONDA PROMPT AND TYPE : conda upgrade scikit-learn
        metrics.RocCurveDisplay.from_estimator(clf, X_tst, y_tst)
        from sklearn.metrics import roc_auc_score
        plt.plot([(0, 0) ,(1, 1)],'r--')
        AUC=roc_auc_score(y_tst,  clf.predict_proba(X_tst)[:,1])
        print("\nAUC= %4.2f "% AUC )
        strAUC="%4.2f " % AUC 
        plt.grid();plt.title(Title+", AUC= " + strAUC )
        
        plt.show()
        
 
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
    #------------------------------------------------------------------------ 
    
        
    #---------------------------------------------------------------
    def my_nchoosek(nFeats, nCombs):
        from itertools import combinations
        x=list(range(0,nFeats))
        x=np.asarray(x,np.int32)
    #    L=combs(x)
        L=[c for i in range(nCombs+1) for c in combinations(x,i)]
        return(L)


    def MDC_sklearn(X_train,y_train,X_test):
        from sklearn.neighbors import NearestCentroid
        MDCmodel = NearestCentroid()
        MDCmodel.fit(X_train,y_train)
        classified= MDCmodel.predict(X_test)
        return(classified)

    def KNN_sklearn(X_train,y_train,X_test,K):
        from sklearn.neighbors import KNeighborsClassifier
        KNNmodel = KNeighborsClassifier(n_neighbors=K)
        KNNmodel.fit(X_train,y_train)
        classified= KNNmodel.predict(X_test)
        return(classified,KNNmodel)
    
    def LDA_sklearn(X_train,y_train,X_test):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        LDAmodel = LinearDiscriminantAnalysis()
        LDAmodel.fit(X_train,y_train)
        classified= LDAmodel.predict(X_test)    
        return (classified,LDAmodel)
    
    def LogReg_sklearn(X_train,y_train,X_test):
        from sklearn.linear_model import LogisticRegression
        LogRegmodel = LogisticRegression(class_weight='balanced')
        LogRegmodel.fit(X_train,y_train)
        classified= LogRegmodel.predict(X_test)    
        return (classified,LogRegmodel)
    
    def Bayesian_sklearn(X_train,y_train,X_test):
        from sklearn.naive_bayes import GaussianNB
        Baysmodel = GaussianNB()
        Baysmodel.fit(X_train,y_train)
        classified=Baysmodel.predict(X_test)
        return(classified,Baysmodel)
    
    def Perceptron_sklearn(X_train,y_train,X_test):
        from sklearn.linear_model import Perceptron
        clf = Perceptron(tol=1e-3, random_state=0)
        clf.fit(X_train,y_train)
        classified = clf.predict(X_test)    
        return (classified)

    def MLP_sklearn(X_train,y_train,X_test):
        import numpy as np
        nFeats=np.size(X_train,1)
        from sklearn.neural_network import MLPClassifier
        clf = MLPClassifier(solver='lbfgs', alpha=1e-5,max_iter=1000,
                                hidden_layer_sizes=(nFeats*2, 2), 
                                random_state=1)

        clf.fit(X_train,y_train)
        classified= clf.predict(X_test)    
        return (classified)

    def SVM_sklearn(X_train,y_train,X_test):
        from sklearn.svm import NuSVC
        clf = NuSVC(kernel='rbf',degree=3,class_weight='balanced')
        clf.fit(X_train,y_train)
        classified= clf.predict(X_test)    
        return (classified)

    def RF_sklearn(X_train,y_train,X_test):
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(n_estimators=10)
        clf.fit(X_train,y_train)
        classified= clf.predict(X_test)    
        return (classified)

    def CART_sklearn(X_train,y_train,X_test):
        from sklearn.tree import DecisionTreeClassifier # Import Decision Tree Classifier
        clf = DecisionTreeClassifier(class_weight='balanced')
        clf.fit(X_train,y_train)
        classified= clf.predict(X_test)    
        return (classified)



    # -------------- MAIN PROGRAM ------------------------------
    U.cls()
    classifierNames = [
    "MDC classifier",
    "KNN classifier",
    "Bayesian classifier",
    "LDA classifier",
    "LogReg classifier",
    "PERCEPTRON_classifier",
    "MLP_classifier",
    "SVM_classifier",
    "RandomForest_classifier",
    "CART_classifier",
    ]

    fileNames=['0. Breast_Cancer_proteom_1.csv',
    '1. Breast_Cancer_proteom_2.csv',
    '2. Leukemia.csv',
    '3. Glaucoma.csv',
    ]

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

    print("DATA FOLDERS: \n"
        "0. Breast_Cancer_proteom_1.csv",
        "1. Breast_Cancer_proteom_2.csv",
        "2. Leukemia.csv",
        "3. Glaucoma.csv")
    dataChoise=int(input("CHOOSE A FOLDER: "))

    (X,y,fNames)=loadData(dataChoise)
      
    #2. Classify
    #2.1. determine desired features. max=1/3 of members of smallest class
    nFeats=np.size(X,1)
    nClasses=int(np.max(y)+1)
    SUM=np.zeros(nClasses)
    for i in range(nClasses):
        SUM[i]=np.sum(y==i)
    print("class members:",end='');print(SUM) 
    minClass=np.min(SUM)   
    desiredFeatures=20;int(np.round(minClass/3))
    if(desiredFeatures>len(fNames)):
        desiredFeatures=int(np.round(len(fNames)/3))
    if(desiredFeatures>8):
        desiredFeatures=8
    print("1/3 of smallest class gives max number\nof allowed features= %d"
          % desiredFeatures)
    
    #2.2. for increasing number of features, up to max allowed, classify samples    

    nCombs=3#desiredFeatures
    L=my_nchoosek(desiredFeatures, nCombs)
    L1=L[desiredFeatures+1:len(L)]
    
    # U.RETURN()
    maxAccuracy=0
    for iCombs in range (len(L1)):
        feats=L1[iCombs]
        X_train=X[:,feats]
        y_train=y
        y_test=[]
        
        for i in range(np.size(X,0)):
            X_test=X[i,feats]
            X_test=X_test.reshape(1,-1)
            
            #Have to add the following 
            if (clChoice==0):
                (classified)=MDC_sklearn(X_train, y_train, X_test)
            elif (clChoice==1):
                K=3;(classified,model)=KNN_sklearn(X_train, y_train, X_test, K)
            elif (clChoice==2):
                (classified,model)=Bayesian_sklearn(X_train, y_train, X_test)
            elif (clChoice==3):
                (classified,model)=LDA_sklearn(X_train, y_train, X_test)
            elif (clChoice==4):
                (classified,model)=LogReg_sklearn(X_train, y_train, X_test)
            elif (clChoice==5):
                (classified) = Perceptron_sklearn(X_train, y_train, X_test)
            elif (clChoice==6):
                (classified) = MLP_sklearn(X_train, y_train, X_test)
            elif (clChoice==7):
                (classified) = SVM_sklearn(X_train, y_train, X_test)
            elif (clChoice==8):
                (classified) = RF_sklearn(X_train, y_train, X_test)
            elif (clChoice==9):
                (classified) = CART_sklearn(X_train, y_train, X_test)

            y_test.append(classified)
        # print(np.shape(y_test))
        #3. Calculate accuracy
        y_test=np.asarray(y_test)
        y_test=y_test.reshape(1,-1)    
        
        z=y_train-y_test
        accuracy=np.sum(z==0)
        if(accuracy>maxAccuracy):
            indx=np.asarray(feats,int)
            print("\nfeature numbers: ",indx)
            print("features names:\n",fNames[indx])
            print('\n -->%%accuracy: %4.2f%%' %(100*accuracy/len(X)))
            print("=============================================")
            print("\n\n------------%s CLASSIFICATION RESULTS for %d features -----------------" 
                  % (classifierNames[clChoice],len(feats)))
            maxAccuracy=accuracy
            percAccuracy=100*accuracy/len(X)
            print("Data used: %s "% fileNames[dataChoise])
            print("classifier used: %s" % classifierNames[clChoice])
            print("\nNumber of features used: %d" % len(indx));
            print("feature Names: ",end='');print(fNames[indx])
            print("\ncorrectly classified samples: %4d out of %4d samples" % 
                  (accuracy,len(X)));
            print("percent Accuracy: %4.2f%%"% percAccuracy)
            fz=12
            
            
            if(np.size(X_train,1)==2):            
                fz=6
                t=str(round(100*accuracy/len(X),2))+'%'
                Title="2D Scatter diagram using " + classifierNames[clChoice] +", accuracy= " +t
                plot2d_ClusterScatterDiagram(X_train,y_train,Title,fNames[indx],fz)
               
            elif(np.size(X_train,1)==3):
                fz=6
                t=str(round(100*accuracy/len(X),2))+'%'
                Title="3d Scatter diagram using " + classifierNames[clChoice] +", accuracy= " +t
                X_train = np.asarray(X_train, dtype=float)
                y_train = np.asarray(y_train, dtype=float)
                plot3d_ClusterScatterDiagram(X_train,y_train,Title,fNames[indx],fz)

            elif(np.size(X_train,1)>3):
                fz=6
                t=str(round(100*accuracy/len(X),2))+'%'
                Title="ROC diagram using " + classifierNames[clChoice] +", accuracy= " +t
                roc_curve(X_train, y_train,Title,model,fz)    
 