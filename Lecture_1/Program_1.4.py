# -*- coding: utf-8 -*-
"""
Created on Tue Sep 15 12:17:22 2020

@author: medisp-2
"""

import numpy as np
import matplotlib.pyplot as plt
import moduleUtils  as U


# --- MDC classifier
def MDCdistance(xPatt, Class):
    nFeats = np.size(Class, 1)
    meanClass = np.zeros(nFeats, dtype='float')
    # 1.find means of features
    for j in range(nFeats):
        meanClass[j] = np.mean(Class[:, j])
    sumA = 0
    sumB = 0
    # 2.find distance from Class mean
    for j in range(nFeats):
        sumA = sumA + meanClass[j] * xPatt[j]
        sumB = sumB + meanClass[j] ** 2
    d = sumA - 0.5 * sumB
    return (d)


def MDC_classifier(xPatt, superClass, classLabels):
    classified = 0
    nFeats = np.size(superClass, 1)
    # 1.---find number of classes---
    nClasses = 0
    L = len(classLabels)
    for i in range(L):
        k = (int(classLabels[i]))
        if (k > nClasses):
            nClasses = k

    # 2.---- find number of patterns per class---
    nPatts = np.zeros((nClasses + 1), float)
    for j in range(nClasses + 1):
        nPatts[j] = 0
        for i in range(L):
            k = (int(classLabels[i]))
            if (k == j):
                nPatts[j] = nPatts[j] + 1

    # 3.find distances of xPatt from each class
    d = np.zeros(nClasses + 1, float)
    P = 0
    for i in range(nClasses + 1):
        K = np.int32(nPatts[i])
        Class = np.zeros((K, nFeats), float)
        Class = superClass[P:P + K, ]
        P = P + K
        d[i] = MDCdistance(xPatt, Class)

    print("distances from each class", end='')
    print(d)
    # 4.find class with highest value
    maxV = 0
    for i in range(len(d)):
        if (d[i] > maxV):
            maxV = d[i]
            indx = i
    classified = indx + 1
    return (classified)


# -------------- MAIN PROGRAM ------------------------------

U.cls()

class1 = [[1, 3], [-2, 4], [-1, 5]]   # Let a 2 feature 5 pattern class1
class2 = [[4, 5], [4, 8], [3, 6]]   # Let a 2 feature 5 pattern class2
class3 = [[6, 5], [7, 8], [5, 6]]   # Let a 2 feature 5 pattern class3
fNames = ["feat1", "feat2"]
xPatt = [5, 9]
nPatts1 = np.size(class1, 0)
nPatts2 = np.size(class2, 0)
nPatts3 = np.size(class3, 0)
nFeats = np.size(class1, 1)
print(nPatts1, nPatts2, nPatts3)

class1 = np.asarray(class1, float)
class2 = np.asarray(class2, float)
class3 = np.asarray(class3, float)
superClass = np.concatenate((class1, class2, class3), 0)
N = nPatts1 + nPatts2 + nPatts3
x1 = ['0' for x in range(0, nPatts1)]
x2 = ['1' for x in range(0, nPatts2)]
x3 = ['2' for x in range(0, nPatts3)]
classLabels = np.array((x1 + x2 + x3))

fz = 6
plt.figure(figsize=(fz, fz))
plt.plot(class1[:, 0], class1[:, 1], 'o', color='b')
plt.plot(class2[:, 0], class2[:, 1], 'x', color='r')
plt.plot(class3[:, 0], class3[:, 1], '*', color='g')

plt.plot(xPatt[0], xPatt[1], '*', color='k', markersize=12)
plt.grid()
plt.legend(('class1', 'class2', 'class3', 'unknown pattern'), loc='best')
plt.xlabel(fNames[0])
plt.ylabel(fNames[1])
plt.title('Scatter diagram of : ' + fNames[0] + ' Vs ' + fNames[1])

# plot lines between xPatt and means of classes
# find means of class1
meanClass1 = np.zeros(nFeats, dtype='float')
for j in range(nFeats):
    meanClass1[j] = np.mean(class1[:, j])

# find means of class2
meanClass2 = np.zeros(nFeats, dtype='float')
for j in range(nFeats):
    meanClass2[j] = np.mean(class2[:, j])

# find means of class3
meanClass3 = np.zeros(nFeats, dtype='float')
for j in range(nFeats):
    meanClass3[j] = np.mean(class3[:, j])

plt.plot((xPatt[0], meanClass1[0]),
         (xPatt[1], meanClass1[1]), '--', color='k')
plt.plot((xPatt[0], meanClass2[0]),
         (xPatt[1], meanClass2[1]), '--', color='k')
plt.plot((xPatt[0], meanClass3[0]),
         (xPatt[1], meanClass3[1]), '--', color='k')
plt.show()
classified = MDC_classifier(xPatt, superClass, classLabels)
print('pattern is classified to class %4d' % classified)

