
# ---------------------------------------------------------------
import numpy as np
def my_nchoosek(nFeats, nCombs):
    from itertools import combinations
    x = list(range(0, nFeats))
    x = np.asarray(x, np.int32)
    #    L=combs(x)
    L = [c for i in range(nCombs + 1) for c in combinations(x, i)]
    return (L)

nScripts=1 #(0,1,2)

#------------------------------------------------------------------
#--------------------1st Script------------------------------------
#------------------------------------------------------------------
if(nScripts==0):

    import numpy as np
    import moduleUtils as U
    def normalizeData(X):
        nPatts=np.size(X,0);nFeats=np.size(X,1)
        M=np.zeros(nFeats);S=np.zeros(nFeats)
        for i in range (nFeats):
            M[i]=np.mean(X[:,i])
            S[i]=np.std(X[:,i],dtype=np.float32)
    
        for i in range(nPatts):
            for j in range(nFeats):
                X[i,j]=(X[i,j]-M[j])/S[j]
                
        return(X)
    #------------- main program --------------------------------
    U.cls()    
    class1      = [[0, 3], [-1, 3], [-2, 3], [-3, 3], [-4, 3]]   # Let a 2 feature 5 patterns class1
    class2 = [[5, 5], [6, 5], [6, 6], [6, 7], [7, 5]]   # Let a 2 feature 5 patterns class2
    print(class1)
    print(class2)
    class1 = np.array(class1, float)
    class2 = np.array(class2, float)
    
    nPattClass1 = np.size(class1, 0)
    nPattClass2 = np.size(class2, 0)
    y = np.concatenate((np.zeros(nPattClass1, int),
                                            np.ones(nPattClass2, int)))
    X = np.concatenate((class1, class2), axis=0)
    print ('\noriginal data: \n',X)


    X1=normalizeData(X)
    print ('\nnormalized data: \n',X1)
    
    from sklearn import preprocessing
    from sklearn.preprocessing import StandardScaler
    scaler = preprocessing.StandardScaler().fit(X)
    X2 = scaler.transform(X)
    print ('\nsklearn normalized data: \n',X2)
#------------------------------------------------------------------
#--------------------2nd Script------------------------------------
#------------------------------------------------------------------

elif(nScripts==1):
            # featureReduction.py
    # featureReduction.py
    import numpy as np
    import scipy as sc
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
        print(P)
        for x in range(nFeats):
            if (P[z1[x]] <= pValue):
                ic = ic + 1
        z1 = z1[0:ic]
        print(z1)
        
        
        class1 = class1[:, z1]
        #    print(class1)
        class2 = class2[:, z1]
        #    print(class2)
        fNames = np.asarray(fNames)
        fNames = fNames[z1]
        print("rankedFeatIndices_pvalue: ", end="")
        print(P[z1])
        print("rankedFeatIndices: ", end="")
        print(z1)
        print("rankedFeatNames: ", end="")
        print(fNames)
    
        return (class1, class2, fNames)
    
    
    # ---------------------------------------------------------------------------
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

    # ---------------------------------------------------------------------------
    def loadData():
        fNames = ['MeanValue', 'Standard Deviation', 'Skewness', 'Kurtosis']
        class1 = [  # 'HighGrade Astrocytomas '
            [108.1950, 13.5221, -1.0055, 11.0401],
            [99.8163, 31.3452, -2.6173, 8.696],
            [111.5397, 18.4778, -4.3821, 27.3046],
            [100.6440, 18.9230, -1.8641, 11.7788],
            [105.0272, 29.3023, -2.9349, 10.9273],
            [100.0091, 28.6580, -2.6474, 9.8953],
            [100.2925, 27.3427, -2.5356, 10.0407],
            [97.5669, 35.8405, -2.1224, 6.1935],
            [95.0476, 12.9505, -0.4737, 8.8494],
            [103.0907, 28.6632, -2.7059, 10.3853],
            [109.0998, 15.1674, -3.2902, 25.1649]
        ]
        class2 = [  # LowGrade Astrocytomas_'
            [117.5737, 15.3925, 0.7161, 4.5726],
            [135.0317, 30.6515, -3.1319, 14.7424],
            [148.3923, 17.6253, 0.3425, 2.7406],
            [126.0227, 12.5781, 0.2463, 3.3957],
            [151.8639, 15.5172, -0.4474, 2.5267],
            [137.6961, 17.0530, 0.2493, 3.6760],
            [151.1791, 12.0604, -0.0149, 2.8181],
            [102.5238, 48.5003, -0.8948, 3.3838],
            [100.0068, 33.5143, -0.3790, 6.1488],
            [129.0522, 15.4521, -0.1956, 4.1001]
        ]
        return (class1, class2, fNames)
    
    
    # =======================================================
    # ----------------  MAIN PROGRAM  -----------------------
    # =======================================================
  
    import moduleUtils as U
    U.cls()
    (class1, class2, fNames) = loadData()
    class1 = np.asarray(class1, dtype=float)
    class2 = np.asarray(class2, dtype=float)
    nFeats = np.size(class1, 1)
    fNames = np.asarray(fNames)

    chooseFeatReductionMethod =0  #(0:4)
    if (chooseFeatReductionMethod == 0):  # Significance Test ranking only
        chooseSignTest = 0  # 0: ttest, 1:MU-test
        pValue = 0.01  # reduce features by smallest p
        (class1, class2, fNames) = signTestRanking(class1, class2, fNames, chooseSignTest, pValue)

    elif (chooseFeatReductionMethod == 1):  # correlation ranking
        corrValue = 0.5  # select features by smallest correlation
        (class1, class2, fNames) = corr_Ranking(class1, class2, fNames, corrValue)
        print("correlation Ranking")

    elif (chooseFeatReductionMethod == 2):  # Mixed criterion (correlation+signif. test)
        significanceTest = 1  # 0: ttest, 1:wilkcoxon test : rank all features by larger mixed criterion
        (class1, class2, fNames) = mixedCriterion_Ranking(class1, class2, fNames, significanceTest)
        print("Mixed Criterion Ranking")

    elif (chooseFeatReductionMethod == 3):  # PCA ranking
        desiredVariancePercentage = 0.2  # reduce features by retaining those with
        # sum of variances up to desiredVariancePercentage
        (class1, class2, fNames) = PCA_Ranking(class1, class2, desiredVariancePercentage)
        print("PCA Ranking")

    elif (chooseFeatReductionMethod == 4):  # RFE wrapper
        classif = 2  # 0: for logistic regressor 1:for RF regressor 2:ExtraTreesClassifier
        # 3.DecisionTreeRegressor
        (class1, class2, fNames) = RFE_wrapper(class1, class2, fNames, classif)
        print("RFE_wrapper")

    print("class1 ranked")
    print(class1)
    print("class2 ranked")
    print(class2)
    print("ranked features")
    print(fNames)

#--------------------------------------------------------


#------------------------------------------------------------------
#--------------------3rd Script------------------------------------
#------------------------------------------------------------------
elif(nScripts==2):
    import numpy as np
    import matplotlib.pyplot as plt
    
    #-------------------------------------------------------------------
    
    def loadData2():
        featsNames = ['mean', 'standard Deviation', 'skewness', 'kurtosis']
        class1 = [   # microscopy images of cervical Ca 5-years non-survivors
            [131.35, 38.58, 0.23894, 2.9015],
            [164.11, 21.972, -0.0013328, 2.7228],
            [150.05, 22.108, 0.085606, 2.8163],
            [169.52, 22.394, 0.10823, 2.6467],
            [159.44, 23.22, -0.0020959, 2.585],
            [145.39, 16.517, 0.12471, 2.3972],
            [108.82, 24.038, 0.2161, 2.3497],
            [127.11, 22.186, 0.18473, 2.2985],
            [130.45, 17.907, 0.42612, 2.5721],
            [118.8, 25.907, 0.29538, 2.6881],
            [138.8, 25.896, 0.36752, 2.5331],
            [151.18, 18.881, 0.41188, 2.8039],
            [156.28, 24.799, 0.13559, 2.4917],
            [153.32, 29.878, 0.11923, 2.3113],
            [140.85, 27.791, 0.27059, 2.3632],
            [140.92, 29.667, 0.16173, 2.3855],
            [137.01, 29.869, 0.18743, 2.397],
            [147.71, 28.388, 0.054598, 2.4727],
            [113.36, 29.952, 0.39364, 2.5637],
            [123.92, 30.482, 0.23871, 2.4988],
            [136.87, 23.505, 0.22786, 2.4613],
            [136.36, 24.655, 0.19578, 2.4035],
            [130.26, 27.7, 0.17439, 2.505],
            [143.38, 26.278, 0.10052, 2.4845],
            [138.7, 26.622, 0.31597, 2.3737],
            [149.64, 24.757, 0.20055, 2.3103],
    
        ]
            
        #----------------------------------------------------
        class2 =[ 
           # microscopy images of cervical Ca  5-year survivors
            [91.13, 22.355, 0.027635, 2.8102],
            [90.575, 29.5, 0.58353, 2.5318],
            [92.832, 28.751, 0.33067, 2.7629],
            [88.181, 28.642, 0.27494, 2.4152],
            [90.709, 30.939, 0.37855, 2.4851],
            [104.05, 35.792, 0.52814, 2.7435],
            [98.342, 36.193, 0.35172, 2.2441],
            [99.269, 26.342, 0.1492, 2.5312],
            [94.845, 31.323, 0.29206, 2.4237],
            [161.65, 17.314, 0.54258, 2.4952],
            [139.76, 19.887, 0.67346, 2.5673],
            [146.79, 20.749, 0.59332, 2.5536],
            [135.71, 21.629, 0.7011, 2.6016],
            [132.78, 19.188, 0.68376, 2.6227],
            [144.19, 19.955, 0.56923, 2.5648],
            [137, 22.193, 0.62745, 2.5139],
            [130.64, 20.973, 0.75887, 2.6656],
            [138.88, 20.66, 0.63738, 2.7213],
            [131.78, 22.323, 0.74514, 2.6985],
            [132.77, 22.599, 0.7028, 2.6367],
            [138.33, 21.06, 0.51725, 2.7121],
            [142.46, 26.016, 0.57662, 2.4987],
            [158.37, 22.355, 0.46325, 2.5201],
            [132.62, 22.586, 0.72381, 2.7383],
            [154.72, 21.404, 0.54958, 2.4043],
            [140.22, 26.547, 0.54553, 2.4363],
            [140.45, 25.769, 0.47033, 2.5039],
            [138.71, 25.652, 0.58671, 2.5203],
            [138.46, 25.098, 0.59268, 2.5743],
        ]
    
    
        return (class1, class2, featsNames)
    
    
     
    # ----------------------------------------------------------------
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
    # ------------------------------------------------
    def scatterDiagrams2d(class1, class2, fNames, maxAcc, classifierName ):
        ##plot
    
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
    # ------------------------------------------------------
    def normalizeData_2class(class1, class2):
        nPatts1 = np.size(class1, 0)
        nPatts2 = np.size(class2, 0)
        sClass = np.concatenate((class1, class2), axis=0)
    
        nFeats = np.size(sClass, 1)
        nPatts = np.size(sClass, 0)
        Means = np.zeros(nFeats, float)
        STDs = np.zeros(nFeats, float)
        for j in range(nFeats):
            Means[j] = np.mean(sClass[:, j])
            STDs[j] = np.std(sClass[:, j])
        for i in range(nPatts):
            for j in range(nFeats):
                sClass[i, j] = (sClass[i, j] - Means[j]) / STDs[j]
    
        class1 = sClass[0:nPatts1, :nFeats]
        class2 = sClass[(nPatts1 + 1):(nPatts1 + 1) + nPatts2, :nFeats]
        return (class1, class2, Means, STDs)
    
    
    # ---------------------------------------------------------------
    def my_nchoosek(nFeats, nCombs):
        from itertools import combinations
        x = list(range(0, nFeats))
        x = np.asarray(x, int)
        #    L=combs(x)
        L = [c for i in range(nCombs + 1) for c in combinations(x, i)]
        return (L)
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
    
    #--------------------------------------------------------------------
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

    #--------------------------------------------------------------------
    def STOP():
        import sys
        sys.exit()
    # ================================================
    # =============== MAIN PROGRAM ===================
    # ================================================
    import moduleUtils as U
    
    U.cls()
    
    (class1, class2, fNames) =loadData2()
    class1 = np.asarray(class1)
    class2 = np.asarray(class2)
    fNames = np.asarray(fNames, str)
    print(np.shape(class1))
    (class1, class2, Means, STDs) = normalizeData_2class(class1, class2)
    nFeats = np.size(class1, 1)
    nPattClass1 = np.size(class1, 0)
    nPattClass2 = np.size(class2, 0)
    namesOfClassifiers = ['0:MDC classifier', '1:KNN classifier', '2:Bayesian classifier',
                          '3:LDA classifier', '4:LogReg classifier', 
                          '5:PERCEPTRON_classifier', '6:MLP_classifier', '7:SVM_classifier',
                          '8:RandomForest_classifier', '9:CART_classifier']
    EVALUATION_METHOD = ['0:LOO_evaluation', '1:K_FOLD_Evaluation']

    namesOfClassifiers = np.asarray(namesOfClassifiers)
    EVALUATION_METHOD = np.asarray(EVALUATION_METHOD)
    # ======================================
    clChoice = 0  # CHOICE OF CLASSIFIER
    evalChoice=0 # CHOICE OF EVALUATION METHOD
    # ======================================
    class1 = np.asarray(class1)
    class2 = np.asarray(class2)
    fNames = np.asarray(fNames)
    
     
    
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    nFeatsTotal = nFeats
    nCombs = nFeats  # nCombs between 2 and nFeats
    #
    L = my_nchoosek(nFeats, nCombs)
    L=np.asarray(L,dtype=object)
    L1 = L[nFeats + 1:len(L)]
    
    t1 = U.tic()
    bestFeatures = []
    maxAccuracy = 1
    bestTT = np.zeros((2, 2), int)  # for 2 classes
    combinedClassesLabels = np.concatenate((np.zeros(nPattClass1, int),
                                            np.ones(nPattClass2, int)), axis=0)
    

    for iCombs in range(len(L1)):
        cl1 = class1[:, L1[iCombs]]
        cl2 = class2[:, L1[iCombs]]
        feats = L1[iCombs]
        feats = np.asarray(feats)

        combinedClasses = np.concatenate((cl1, cl2), axis=0)
        nPattCombinedClasses = np.size(combinedClasses, 0)
        
        if (evalChoice==0):
            truthTable = LOOEvaluation(combinedClasses, combinedClassesLabels, clChoice)
        elif (evalChoice==1):
            Kfolds=3
            truthTable=K_FOLD_Evaluation(combinedClasses, combinedClassesLabels, clChoice,Kfolds)
        #********** have to include the other evaluation methods (Kfold + HoldOut)  ****  
        
        accuracy = 100 * (truthTable[0, 0] + truthTable[1, 1]) / np.sum(truthTable)


        if (accuracy > maxAccuracy):
            maxAccuracy = accuracy
            bestFeatures = feats
            bestTT = truthTable
            classifierName = namesOfClassifiers[clChoice]
            evaluation_name= EVALUATION_METHOD[evalChoice]
            printAccuracies(truthTable, fNames[feats], classifierName,evalChoice)
            print('classifier used: %s' % namesOfClassifiers[clChoice])
            print("evaluation method: ",EVALUATION_METHOD[evalChoice])
            if (len(feats) == 2):
                scatterDiagrams2d(cl1, cl2, fNames[feats], accuracy, classifierName)
            elif (len(feats) == 3):
                scatterDiagrams3d(cl1, cl2, fNames[feats], accuracy, classifierName)
            print("=================================================")            

    
    print("FINAL: BEST RESULTS")
    cl1 = class1[:, bestFeatures]
    cl2 = class2[:, bestFeatures]
    fN = fNames[bestFeatures]
    nClassif = namesOfClassifiers[clChoice]
    printAccuracies(bestTT, fN, nClassif,evalChoice)
    print('classifier used: %s' % namesOfClassifiers[clChoice])
    print("evaluation method: ",EVALUATION_METHOD[evalChoice])
    if (len(bestFeatures) == 2):
        scatterDiagrams2d(cl1, cl2, fN, maxAccuracy, nClassif)
    elif (len(bestFeatures) == 3):
        scatterDiagrams3d(cl1, cl2, fN, maxAccuracy, nClassif)
    plt.show()
    U.toc(t1, namesOfClassifiers[clChoice])
     

elif(nScripts==3):    
#------------------------------------------------------------------
#--------------------4th Script------------------------------------
#------------------------------------------------------------------    

    import numpy as np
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
   #--------------------------------------------------------------------  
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

    def BootStrap_Evaluation (X,y,clChoice,epochs):
        nClasses=np.max(y)+1
        TT=np.zeros((nClasses,nClasses),int)
        nPatterns=np.size(X,0)
        for iEpochs in range(epochs):
            percent=0.8
            idx=np.random.choice(nPatterns,np.int(nPatterns*percent))
            x=X[idx,:]
            yy=y[idx]
    #        Z=HoldOutEvaluation(x,yy,clChoice,epochs)
            Z=K_FOLD_Evaluation(x,yy,clChoice,3)
            TT=TT+Z
    #        print("Z: ");print(Z)
        return(TT)
    
     
