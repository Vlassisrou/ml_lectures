
scriptChoice= 5#(1:5)

if(scriptChoice==1):
    # mlp for binary classification
    # based on 1) https://machinelearningmastery.com/tensorflow-tutorial-deep-learning-with-tf-keras/
    #https://www.tensorflow.org/guide/keras/sequential_model
    import numpy as np
    import matplotlib.pyplot as plt
    
    from numpy import where
    def plot2dClusterScatterDiagram(X,y,Title,fNames):
        nClasses=max(y)+1
        for iClass in range(nClasses):
            x= where(y == iClass)
            plt.scatter(X[x, 0], X[x, 1])
        plt.grid();plt.title(Title);
        plt.xlabel(fNames[0]);plt.ylabel(fNames[1])
        z=[]
        for i in range(nClasses):
            z=np.append(z,"class"+str(i+1))
        plt.legend(z,loc='best')
    
    
    #-------------------------------------------------------------------
    def formFakeData(NumberofData,nClasses,nFeats,dist):#====form fake data============ 
        Ndata=[];mu_s=[];sigmas_s=[]
        for i in range(nClasses):
            Ndata=np.append(Ndata,NumberofData)
            mu_s=np.append(mu_s,i*dist)
            sigmas_s=np.append(sigmas_s,0.25)
            
        Ndata=np.asarray(Ndata,int);
        mu_s=np.asarray(mu_s,float);
        sigmas_s=np.asarray(sigmas_s,float)
    
        X=np.zeros((np.sum(Ndata),nFeats),float)
        y=np.zeros(np.sum(Ndata),int);ic=0;
        
        for iClasses in range(nClasses):
            for n in range (Ndata[iClasses]):
                X[ic]=np.random.normal(mu_s[iClasses],sigmas_s[iClasses],nFeats)
                y[ic]=iClasses
                ic=ic+1;
        fNames=[]
        fNames=np.asarray(fNames)
        for i in range(nFeats):
            fNames=np.append(fNames,'Feat_'+str(i))
        print("Feature Names",end='');print(fNames)        
    
        return(X,y,fNames)
    #------------------------------------------------------------------
    #------------------------SCRIPT 1 MAIN PROGRAM---------------------
    #------------------------------------------------------------------
    import moduleUtils as U
    U.cls()
    nClasses=2 #desired classes of fake data
    nFeats=2 #desired features of fake data
    dist=0.9 #between classes distance *******************
    numberOfFakeDataPerClass=500
    (X,y,fNames)=formFakeData(numberOfFakeDataPerClass,nClasses,nFeats,dist)
    
    X=np.asarray(X);y=np.asarray(y)
    fNames=np.asarray(fNames)
    from sklearn.model_selection import train_test_split
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    from sklearn import preprocessing
    
    # (X,y,fNames)=loadData()
    print(X.shape);print(y.shape)
    N=np.int32(np.size(X,0))
    # split into train and test datasets
    (xTrain, xTest, yTrain, yTest) = train_test_split(X, y, test_size=0.33)
    print(xTrain.shape, xTest.shape, yTrain.shape, yTest.shape)
    nFeats=np.size(X,1)
    
    MLP = Sequential()
    MLP.add(Dense(nFeats*6, activation='relu', kernel_initializer='he_normal', input_shape=(nFeats,)))
    MLP.add(Dense(nFeats*4, activation='relu', kernel_initializer='he_normal'))
    MLP.add(Dense(nFeats*2, activation='relu', kernel_initializer='he_normal'))
    MLP.add(Dense(nFeats*1, activation='relu', kernel_initializer='he_normal'))
    MLP.add(Dense(1, activation='sigmoid'))
    # compile the model
    MLP.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    MLP.fit(xTrain, yTrain, epochs=100, batch_size=32, verbose=2)
    
    (_,accuracy) = MLP.evaluate(xTest, yTest, verbose=2)
    print('Test Accuracy: %.2f %%' % (100*accuracy))
    fz=12;plt.figure(figsize=(fz,0.9*fz));
    #-------------Plot original data scatter  ----------------------
    ttext="scatter diagram of 2 features "+"between classes distance %4.2f" % (dist)+", MLP accuracy= %4.2f %%" % (100*accuracy)
    Title=ttext
    plot2dClusterScatterDiagram(X[:,[0,1]],y,Title,fNames)
    plt.show()



elif(scriptChoice==2):
    import numpy as np
    
    import matplotlib.pyplot as plt
    #------------------------------------------------------------------
    
    from numpy import where
    def plot2dClusterScatterDiagram(X,y,Title,fNames):
        nClasses=max(y)+1
        for iClass in range(nClasses):
            x= where(y == iClass)
            plt.scatter(X[x, 0], X[x, 1])
        plt.grid();plt.title(Title);
        plt.xlabel(fNames[0]);plt.ylabel(fNames[1])
        z=[]
        for i in range(nClasses):
            z=np.append(z,"class"+str(i+1))
        plt.legend(z,loc='best')
    
    
    #-------------------------------------------------------------------
    def formFakeData(NumberofData,nClasses,nFeats,dist):#====form fake data============ 
          
        Ndata=[];mu_s=[];sigmas_s=[]
        for i in range(nClasses):
            Ndata=np.append(Ndata,NumberofData)
            mu_s=np.append(mu_s,i*dist)
            sigmas_s=np.append(sigmas_s,0.25)
            
        Ndata=np.asarray(Ndata,int);
        mu_s=np.asarray(mu_s,float);
        sigmas_s=np.asarray(sigmas_s,float)
    
        X=np.zeros((np.sum(Ndata),nFeats),float)
        y=np.zeros(np.sum(Ndata),int);ic=0;
        
        for iClasses in range(nClasses):
            for n in range (Ndata[iClasses]):
                X[ic]=np.random.normal(mu_s[iClasses],sigmas_s[iClasses],nFeats)
                y[ic]=iClasses
                ic=ic+1;
        fNames=[]
        fNames=np.asarray(fNames)
        for i in range(nFeats):
            fNames=np.append(fNames,'Feat_'+str(i))
        print("Feature Names",end='');print(fNames)        
    
        return(X,y,fNames)
    #------------------------------------------------------------------
    #------------------------MAIN PROGRAM - SCRIPT 2-------------------
    #------------------------------------------------------------------
    import moduleUtils as U
    U.cls()
    
    nClasses=3 #desired classes of fake data
    nFeats=2 #desired features of fake data
    dist=.5 #between classes distance *******************
    numberOfFakeDataPerClass=200
    (X,y,fNames)=formFakeData(numberOfFakeDataPerClass,nClasses,nFeats,dist)
    
    X=np.asarray(X);y=np.asarray(y)
    fNames=np.asarray(fNames)
    
    from sklearn.model_selection import train_test_split
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    from sklearn import preprocessing
    
    # (X,y,fNames)=loadData()
    print(X.shape);print(y.shape)
    
    print(type(y))
    
    N=np.int32(np.size(X,0))
    # split into train and test datasets
    
    (xTrain, xTest, yTrain, yTest) = train_test_split(X, y, test_size=0.33)
    print(type(yTrain))
    
    print(xTrain.shape, xTest.shape, yTrain.shape, yTest.shape)
    nFeats=np.size(X,1)
    print(yTrain[0:10])
    MLP = Sequential()
    MLP.add(Dense(nFeats*6, activation='relu', kernel_initializer='he_normal', input_shape=(nFeats,)))
    MLP.add(Dense(nFeats*4, activation='relu', kernel_initializer='he_normal'))
    MLP.add(Dense(nFeats*2, activation='relu', kernel_initializer='he_normal'))
    MLP.add(Dense(nFeats*1, activation='relu', kernel_initializer='he_normal'))
    MLP.add(Dense(nClasses, activation='softmax'))
    # # compile the model
    MLP.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    MLP.fit(xTrain, yTrain, epochs=150, batch_size=32, verbose=2)
    
    (_,accuracy) = MLP.evaluate(xTest, yTest, verbose=2)
    print('Test Accuracy: %.2f %%' % (100*accuracy))
    
    
    fz=12;plt.figure(figsize=(fz,0.9*fz));
    #-------------Plot original data scatter  ----------------------
    ttext="scatter diagram of 2 features "+"between classes distance %4.2f" % (dist)+", MLP accuracy= %4.2f %%" % (100*accuracy)
    Title=ttext
    plot2dClusterScatterDiagram(X[:,[0,1]],y,Title,fNames)
    plt.show()
    
    
elif(scriptChoice==3):
    from matplotlib import pyplot
    import numpy as np
    import matplotlib.pyplot as plt
    
    #---------------------------------------------------
        
    def loadData(X,y,path1,path2):
        from skimage import io
        N=len(X)
        t1=U.tic()
        XX=np.zeros( (N,28,28),float)
        for i in range(N):
            path=path1;
            if(y[i]==1):
                path=path2
            im = io.imread(path +'/'+ X[i], as_gray=True)
            XX[i,:,:]=im
        U.toc(t1,'to read data: ')    
        return(XX)
    
    #------------------------------------------------------------------
    #------------------------MAIN PROGRAM - SCRIPT 3-------------------
    #------------------------------------------------------------------
    np.random.seed(10)
    
    import moduleUtils as U
    import os
    import tensorflow as tf
    U.cls()
    tf.get_logger().setLevel("ERROR")#for suppressing tf warnings
    
    dataChoice=0
    if (dataChoice==0):
            
        path=""
        grade=["lowGrade","highGrade"]
        path1=path+grade[0]
        path2=path+grade[1]
        X1=os.listdir(path1);y1=np.zeros(len(X1),int)
        X2=os.listdir(path2);y2=np.ones(len(X2),int)
    
        
        X=np.concatenate((X1, X2),axis=0)
        y=np.concatenate((y1, y2),axis=0)
        from sklearn.model_selection import train_test_split
        (xTrain, xTest, yTrain, yTest) = train_test_split(X, y, test_size=0.33)
        
        X_train=loadData(xTrain,yTrain,path1,path2)
        X_test=loadData(xTest,yTest,path1,path2)
        
        print('x_train: =',  X_train.shape)
        print('x_test: =',  X_test.shape)
        y_train=yTrain;y_test=yTest
        
        
        
    elif(dataChoice==1):
        from tensorflow.keras.datasets.mnist import load_data
        (X_train, y_train), (X_test, y_test) = load_data()
        print('x_train: =',  X_train.shape)
        print('x_test: =',  X_test.shape)
    
    
    # verify expected image quality
    for iMage in range(16):
        # define subplot
        ic=iMage+1
        plt.subplot(4, 4, ic)
        # plot raw pixel data
        im=X_train[iMage,:]
        plt.imshow(im, cmap=plt.cm.gray,vmin=0,vmax=255)
        plt.axis("off");
    plt.show()



elif(scriptChoice==4):
    from matplotlib import pyplot
    import numpy as np
    import matplotlib.pyplot as plt
    
    #---------------------------------------------------
        
    def loadData(X,y,path1,path2):
        import skimage
        from skimage import filters, io
        N=len(y)
        XX=np.zeros( (N,28,28),float)
        for i in range(N):
            path=path1;
            if(y[i]==1):
                path=path2
            im = io.imread(path +'/'+ X[i], as_gray=True)
            im=np.asarray(im, dtype="float")
            if(y[i]==1):
                im1=filters.gaussian(im)
                im=im1+0.6*im
            XX[i,:,:]=im
        return(XX)
    
    #------------------------------------------------------------------
    #------------------------MAIN PROGRAM - SCRIPT 4-------------------
    #------------------------------------------------------------------
    # MLP for MNIST dataset
    import numpy
    from keras.datasets import mnist
    from keras.utils import to_categorical
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense
    # fix random seed for reproducibility
    seed = 7
    numpy.random.seed(seed)
    
    import moduleUtils as U
    import os
    import tensorflow as tf
    U.cls()
    tf.get_logger().setLevel("ERROR")#for suppressing tf warnings
    
    dataChoice=0
    if (dataChoice==0):
            
        path="./"
        # path=""
        grade=["lowGrade","highGrade"]
        path1=path+grade[0]
        path2=path+grade[1]
        X1=os.listdir(path1);y1=np.zeros(len(X1),int)
        X2=os.listdir(path2);y2=np.ones(len(X2),int)
    

        X=np.concatenate((X1, X2),axis=0)
        y=np.concatenate((y1, y2),axis=0)
        from sklearn.model_selection import train_test_split
        (xTrain, xTest, yTrain, yTest) = train_test_split(X, y, test_size=0.33)
        
        X_train=loadData(xTrain,yTrain,path1,path2)
        X_test=loadData(xTest,yTest,path1,path2)
        
        print('x_train: =',  X_train.shape)
        print('x_test: =',  X_test.shape)
        y_train=yTrain;y_test=yTest
       #--------------store image names in X----------------------------------
    
        path="./"
        grade=["lowGrade","highGrade"]
        path1=path+grade[0]
        path2=path+grade[1]
        X1=os.listdir(path1);y1=np.zeros(len(X1),int)
        X2=os.listdir(path2);y2=np.ones(len(X2),int)
        print(np.shape(X1),np.shape(X2))
        # U.RETURN()

        X=np.concatenate((X1, X2),axis=0)
        y=np.concatenate((y1, y2),axis=0)
        from sklearn.model_selection import train_test_split
        (xTrain, xTest, yTrain, yTest) = train_test_split(X, y, test_size=0.33)
            #------------------load images on to X_train X_test------------------------------
        X_train=loadData(xTrain,yTrain,path1,path2)
        X_test=loadData(xTest,yTest,path1,path2)
        
        print('x_train: =',  X_train.shape)
        print('x_test: =',  X_test.shape)
        y_train=yTrain;y_test=yTest
        n_CNN_epochs=100


        
        
    elif(dataChoice==1):
        from tensorflow.keras.datasets.mnist import load_data
        (X_train, y_train), (X_test, y_test) = load_data()
        n_CNN_epochs=10
    # verify expected image quality
    for iMage in range(16):
        # define subplot
        ic=iMage+1
        plt.subplot(4, 4, ic)
        # plot raw pixel data
        im=X_train[iMage,:]
        plt.imshow(im, cmap=plt.cm.gray,vmin=0,vmax=255)
        plt.axis("off");
    plt.show()
    
    # turn 28*28 images to a 784 vectors for presentation at the MLP input
    
    num_pixels = X_train.shape[1] * X_train.shape[2]
    X_train = X_train.reshape(X_train.shape[0], num_pixels).astype( 'float32' )
    X_test = X_test.reshape(X_test.shape[0], num_pixels).astype( 'float32' )
    
    
    
    # data normalization 
    X_train = X_train / 255
    X_test = X_test / 255
    # turn appropriate labels to 0 or 1's
    y_train = to_categorical(y_train)
    y_test = to_categorical(y_test)
    print(y_train)
    
    num_classes = y_test.shape[1] #find the number of classes in the data
    # design the MLP model
    MLP = Sequential()#define the type of the MLP
    #add hidden layers and output layer 
    MLP.add(Dense(num_pixels, activation='relu', kernel_initializer='he_normal', input_shape=(num_pixels,)))
    MLP.add(Dense(num_classes, activation='softmax'))	
    # build the MLP 
    MLP.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    MLP.fit(X_train, y_train, epochs=n_CNN_epochs, batch_size=100, verbose=2)
    # Evaluate the model
    print('\nmodel evaluation:')
    loss,accuracy = MLP.evaluate(X_test, y_test, verbose=2)
    



elif(scriptChoice==5):
    from matplotlib import pyplot
    import scipy as sc
    import numpy as np
    import matplotlib.pyplot as plt
    import time
    
    # example of a cnn for image classification
    from numpy import asarray
    from numpy import unique
    from numpy import argmax
    from tensorflow.keras.datasets.mnist import load_data
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense
    from tensorflow.keras.layers import Conv2D
    from tensorflow.keras.layers import MaxPool2D
    from tensorflow.keras.layers import Flatten
    from tensorflow.keras.layers import Dropout
    
    #---------------------------------------------------
    def loadData(X,y,path1,path2):
        import skimage
        from skimage import filters, io
        N=len(X)
        XX=np.zeros( (N,28,28),float)
        for i in range(N):
            path=path1;
            if(y[i]==1):
                path=path2
            im = io.imread(path +'/'+ X[i], as_gray=True)

            im=np.asarray(im, dtype="float")
            if(y[i]==1):
                im1=filters.laplace(im)
                im=im1+0.6*im
            XX[i,:,:]=im
        return(XX)
    #------------------------------------------------------------------
    #------------------------MAIN PROGRAM - SCRIPT 5-------------------
    #------------------------------------------------------------------
    #read image
    seed = 7
    np.random.seed(seed)    
    import moduleUtils as U
    import os
    import tensorflow as tf
    U.cls()
    tf.get_logger().setLevel("ERROR")#for suppressing tf warnings
    
    dataChoice=0
    if (dataChoice==0):
            
        # path="f:/CRC2_data_cropped/"
        path="./"
        # path=""
        grade=["lowGrade","highGrade"]
        path1=path+grade[0]
        path2=path+grade[1]
        X1=os.listdir(path1);y1=np.zeros(len(X1),int)
        X2=os.listdir(path2);y2=np.ones(len(X2),int)
    
        
        X=np.concatenate((X1, X2),axis=0)
        y=np.concatenate((y1, y2),axis=0)
        from sklearn.model_selection import train_test_split
        (xTrain, xTest, yTrain, yTest) = train_test_split(X, y, test_size=0.2)
        
        x_train=loadData(xTrain,yTrain,path1,path2)
        x_test=loadData(xTest,yTest,path1,path2)
        
        print('x_train: =',  x_train.shape)
        print('x_test: =',  x_test.shape)
        y_train=yTrain;y_test=yTest
        
        # U.RETURN()
    elif(dataChoice==1):
        from tensorflow.keras.datasets.mnist import load_data
        (x_train, y_train), (x_test, y_test) = load_data()
        print('x_train: =',  x_train.shape)
        print('x_test: =',  x_test.shape)
        # U.RETURN()
    # verify expected image quality
    for iMage in range(16):
        # define subplot
        ic=iMage+1
        plt.subplot(4, 4, ic)
        # plot raw pixel data
        im=x_train[iMage,:]
        plt.imshow(im, cmap=plt.cm.gray,vmin=0,vmax=255)
        plt.axis("off");
    plt.show()
    
    """
    based on the following tutorials
    https://machinelearningmastery.com/tensorflow-tutorial-deep-learning-with-tf-keras/
    https://machinelearningmastery.com/crash-course-convolutional-neural-networks/
    https://machinelearningmastery.com/convolutional-layers-for-deep-learning-neural-networks/
    https://machinelearningmastery.com/pooling-layers-for-convolutional-neural-networks/
    
    """
    
    t1=U.tic()
    print(np.shape(x_test));#(200,28,28)
    # reshape data to have a single channel
    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], x_train.shape[2], 1))
    x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], x_test.shape[2], 1))
    print(np.shape(x_test));#(200,28,28,1);
    # U.RETURN()
    # determine the shape of the input images
    in_shape = x_train.shape[1:]
    print(in_shape)#(28,28,1)
    # U.RETURN()
    
    # determine the number of classes
    n_classes = len(unique(y_train))
    print(in_shape, n_classes)
    
    # normalize pixel values
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    #1. define MLP model to be sequential
    CNN = Sequential()
    #2. define first hidden layer which is a convolutional layer and its pooling layer
    CNN.add(Conv2D(32, (3,3), activation='relu', kernel_initializer='he_uniform', input_shape=in_shape))
    CNN.add(MaxPool2D((2, 2)))
    #then we can add more hidden convolutional hidden layers
    CNN.add(Conv2D(64, (3,3), activation='relu', kernel_initializer='he_uniform', input_shape=in_shape))
    CNN.add(MaxPool2D((2, 2)))
    
    #3.then we ged rid of 20% of the neurons to reduce overfitting
    CNN.add(Dropout(0.2))
    #4. next we stretch the so far processed images into 1-d vectors   
    CNN.add(Flatten())
    
    # 5. next we employ MLP layers 
    CNN.add(Dense(128, activation='relu', kernel_initializer='he_uniform'))
    CNN.add(Dense(64, activation='relu', kernel_initializer='he_uniform'))
    
    #6. and we form the output layer
    CNN.add(Dense(n_classes, activation='softmax'))
    
    #7. then we design the CNN_MLP structure
    CNN.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    #8. fit the model
    CNN.fit(x_train, y_train, epochs=10, batch_size=128, verbose=2)
    #9. and finally we evaluiate the CNN by the x_test data
    loss, accuracy = CNN.evaluate(x_test, y_test, verbose=2)
    print('x_test Accuracy: %.3f' % accuracy)
    U.toc(t1,"for model to run")
    
    
     
        

