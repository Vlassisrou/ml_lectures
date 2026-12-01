import numpy as np
import moduleUtils as U

# ----------------------------------------------------------------
def KNN_sklearn(X_train,y_train,X_test,K):
    from sklearn.neighbors import KNeighborsClassifier
    clf = KNeighborsClassifier(n_neighbors=K)
    clf.fit(X_train,y_train)
    classified= clf.predict(X_test)
    return(classified)
# --------------------------------------------------------

# -------------- MAIN PROGRAM ------------------------------
U.cls()

class1 = [[1, 5], [1, 4], [1, 3]] # Let a 2 feature 3 patterns class1
class2 = [[4, 4], [5, 5], [6, 4]] # Let a 2 feature 3 patterns class2


class1 = np.array(class1, float)
class2 = np.array(class2, float)

X_train=np.concatenate((class1, class2),axis=0)
y_train=np.concatenate( (np.zeros(len(class1),int),
                                      np.ones(len(class2),int)),axis=0)
xPatt = [2, 8]   # Let a 2 feature unknown vector
xPatt=np.asarray(xPatt)
classified = 0

X_test=xPatt.reshape(1,-1)
print("k-Nearest Neighbour (K-NN) classifier")
K = 3
classified = KNN_sklearn(X_train, y_train, X_test, K)

print("pattern X= ", end='')
print(xPatt, end='')
print(" is classified to class %2d" % (classified+1))

