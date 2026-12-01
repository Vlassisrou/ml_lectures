# -*- coding: utf-8 -*-
"""
Created on Tue Sep 15 12:10:39 2020

@author: medisp-2
"""

import numpy as np
import matplotlib.pyplot as plt
class1 = [[5, 7], [4, 8], [6, 7]]   # Let a 2 feature 5 pattern class1
class2 = [[2, 5], [2, 8], [2, 6]]   # Let a 2 feature 4 pattern class2
class1 = np.array(class1, float)
class2 = np.array(class2, float)
xPatt = [3, 8]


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
print(" is classified to class %2d" % (classified+1))

