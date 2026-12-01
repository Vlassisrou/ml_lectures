import numpy as np
import matplotlib.pyplot as plt
class1 = [[6, 7], [5, 8], [6, 6]]   # Let a 2 feature 5 pattern class1
class2 = [[3, 4], [2, 7], [3, 5]]   # Let a 2 feature 4 pattern class2
class1 = np.array(class1, float)
class2 = np.array(class2, float)
xPatt = [3, 8]

CHOICE = int(input("CHOICE(MDC=0 OR KNN=1):"))
if (CHOICE == 0):
    # 2.APPLY MD CLASSIFIER USING SKLEARN BUILT-IN FUNCTION
    from sklearn.neighbors import NearestCentroid
    MDCmodel = NearestCentroid()


    X_train=np.concatenate((class1, class2),axis=0)
    y_train=np.concatenate( (np.zeros(len(class1),int),
                                        np.ones(len(class2),int)),axis=0)
    MDCmodel.fit(X_train,y_train)
    X_test=np.asarray(xPatt)
    X_test=X_test.reshape(1,-1)
    classified= MDCmodel.predict(X_test)

    print("pattern X= ", end='');print(X_test, end='')
    print(" is classified to class %2d" % (classified[0]+1))

elif (CHOICE==1):
# ----------------------------------------------------------------
    def KNN_sklearn(X_train,y_train,X_test,K):
        from sklearn.neighbors import KNeighborsClassifier
        clf = KNeighborsClassifier(n_neighbors=K)
        clf.fit(X_train,y_train)
        classified= clf.predict(X_test)
        return(classified)
# --------------------------------------------------------
    X_train=np.concatenate((class1, class2),axis=0)
    y_train=np.concatenate( (np.zeros(len(class1),int),
                                        np.ones(len(class2),int)),axis=0)
    xPatt=np.asarray(xPatt)
    classified = 0

    X_test=xPatt.reshape(1,-1)
    print("k-Nearest Neighbour (K-NN) classifier")
    K = 1
    classified = KNN_sklearn(X_train, y_train, X_test, K)

    print("pattern X= ", end='')
    print(xPatt, end='')
    print(" is classified to class %2d" % (classified[0]+1))
        