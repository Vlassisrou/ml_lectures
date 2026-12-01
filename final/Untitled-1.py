
import numpy as np
import moduleUtils as U
import pandas as pd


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

def Perceptron_sklearn(X_train,y_train,X_test):
    from sklearn.linear_model import Perceptron
    clf = Perceptron(tol=1e-3, random_state=0)
    clf.fit(X_train,y_train)
    classified = clf.predict(X_test)    
    return (classified)
    
    # -------------- MAIN PROGRAM ------------------------------
import moduleUtils as U
U.cls()

class1 = [[3,2], [-3, 5], [3, 6]]   # Let a 2 feature 5 patterns class1
class2 = [[5, 7], [4, 7], [6, 8]]   # Let a 2 feature 5 patterns class2
xPatt = [6, 4]   # Let a 2 feature unknown vector


class1 = np.array(class1, float)
class2 = np.array(class2, float)

X_train=np.concatenate((class1, class2),axis=0)
y_train=np.concatenate( (np.zeros(len(class1),int),np.ones(len(class2),int)),axis=0)
xPatt=np.asarray(xPatt)
classified = 0
X_test=xPatt.reshape(1,-1)

def show_pred(title, pred):
    print(title)
    print("pattern X= ", end="")
    print(xPatt, end="")
    print(" is classified to class %2d" % (int(pred[0]) + 1))


classified = MDC_sklearn(X_train,y_train,X_test)
show_pred("MDC classifier", classified)


K = 3
classified, _ = KNN_sklearn(X_train, y_train, X_test, K)
show_pred("k-Nearest Neighbour (K-NN) classifier", classified)

classified, _ = Bayesian_sklearn(X_train, y_train, X_test)
show_pred("Bayesian (Naive-Bayesian) classifier", classified)

classified, _ = LDA_sklearn(X_train, y_train, X_test)
show_pred("LDA classifier", classified)

classified, _ = LogReg_sklearn(X_train, y_train, X_test)
show_pred("LogReg classifier", classified)

classified = Perceptron_sklearn(X_train, y_train, X_test)
show_pred("Perceptron classifier", classified)

classified = MLP_sklearn(X_train, y_train, X_test)
show_pred("MLP classifier", classified)

classified = SVM_sklearn(X_train, y_train, X_test)
show_pred("SVM classifier", classified)

classified = RF_sklearn(X_train, y_train, X_test)
show_pred("RF classifier", classified)

classified = CART_sklearn(X_train, y_train, X_test)
show_pred("CART classifier", classified)