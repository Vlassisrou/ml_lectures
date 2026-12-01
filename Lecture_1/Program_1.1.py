# -*- coding: utf-8 -*-
"""
Created on Tue Sep 15 12:09:49 2020

@author: medisp-2
"""

import numpy as np
import matplotlib.pyplot as plt


# --- MDC classifier
def MDCdistance(xPatt, Class):
    nFeats = np.size(Class, 1)
    meanClass = np.zeros(nFeats, dtype='float')
    # find means of features
    for j in range(nFeats):
        meanClass[j] = np.mean(Class[:, j])
    sumA = 0
    sumB = 0
    for j in range(nFeats):
        sumA = sumA + meanClass[j] * xPatt[j]
        sumB = sumB + meanClass[j] ** 2
    d = sumA - 0.5 * sumB
    return (d)


# --------------------------------------------
def MDC_classifier(xPatt, class1, class2):
    classified = 0
    d1 = MDCdistance(xPatt, class1)
    d2 = MDCdistance(xPatt, class2)
    print('distance 1: d1= %6.1f\ndistance 2: d2= %6.1f \n' % (d1, d2))
    if (d1 > d2):
        classified = 1
    else:
        classified = 2
    return (classified)


# -------------- MAIN PROGRAM ------------------------------
class1 = [[5, 7], [4, 8], [6, 7]]   # Let a 2 feature 5 pattern class1
class2 = [[2, 5], [2, 8], [2, 6]]   # Let a 2 feature 4 pattern class2
class1 = np.array(class1, float)
class2 = np.array(class2, float)
xPatt = [3, 8]

classified = MDC_classifier(xPatt, class1, class2)
print("pattern X= ", end='')
print(xPatt, end='')
print(" is classified to class %2d" % classified)
fNames = ["feat1", "feat2", "feat3"]

nFeats = np.size(class1, 1)

fz = 6
plt.figure(figsize=(fz, fz))
plt.plot(class1[:, 0], class1[:, 1], 'o', color='b')
plt.plot(class2[:, 0], class2[:, 1], 'x', color='r')
plt.plot(xPatt[0], xPatt[1], '*', color='k', markersize=12)

plt.grid()
plt.legend(('class1', 'class2', 'unknown pattern'), loc='best')
plt.xlabel(fNames[0])
plt.ylabel(fNames[1])
plt.title('Scatter diagram of : ' + fNames[0] + ' Vs ' + fNames[1])

# plot lines between xPatt and means of classes
meanClass1 = np.zeros(nFeats, dtype='float')
# find means of class1
for j in range(nFeats):
    meanClass1[j] = np.mean(class1[:, j])

meanClass2 = np.zeros(nFeats, dtype='float')
# find means of class2
for j in range(nFeats):
    meanClass2[j] = np.mean(class2[:, j])

plt.plot((xPatt[0], meanClass1[0]),
         (xPatt[1], meanClass1[1]), '--', color='b')
plt.plot((xPatt[0], meanClass2[0]),
         (xPatt[1], meanClass2[1]), '--', color='b')
plt.show()
print(xPatt)
print(meanClass1)

