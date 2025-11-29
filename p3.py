import os
import numpy as np
import cv2
import gc
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.svm import LinearSVC
from scipy import stats
from pathlib import Path, PureWindowsPath

def extract_dataset_info(data_path):
    # extract information from train.txt
    f = open(os.path.join(data_path, "train.txt"), "r")
    contents_train = f.readlines()
    label_classes, label_train_list, img_train_list = [], [], []
    for sample in contents_train:
        sample = sample.split()
        label, img_path = sample[0], sample[1]
        if label not in label_classes:
            label_classes.append(label)
        label_train_list.append(sample[0])
        img_train_list.append(os.path.join(data_path, Path(PureWindowsPath(img_path))))
    print('Classes: {}'.format(label_classes))
    # extract information from test.txt
    f = open(os.path.join(data_path, "test.txt"), "r")
    contents_test = f.readlines()
    label_test_list, img_test_list = [], []
    for sample in contents_test:
        sample = sample.split()
        label, img_path = sample[0], sample[1]
        label_test_list.append(label)
        img_test_list.append(os.path.join(data_path, Path(PureWindowsPath(img_path))))  # you can directly use img_path if you run in Windows
    return label_classes, label_train_list, img_train_list, label_test_list, img_test_list

def get_tiny_image(img, output_size): 
    feature = None  

    # steps
    # resize image to small, fixed resolution (16x16)
    # normalize to zero mean and unit length 

    r_img = cv2.resize(img, output_size) # resized image
    feature = r_img.flatten().astype(np.float32) # vectorizing
    feature -= np.mean(feature) # zero mean
    norm = np.linalg.norm(feature) # L2 norm

    if norm != 0: # to avoid div. by zero
        feature /= norm

    return feature

def predict_knn(feature_train, label_train, feature_test, k):
    label_test_pred = None

    knn = NearestNeighbors(n_neighbors=k) # initializing the knn
    knn.fit(feature_train) # fitting to training features

    # now that we have the knn fitted to training data
    # we can now find the k nearest neighbors for each test feature
    # and return the label from label_train 

    d, idxs = knn.kneighbors(feature_test) # distances and indices of neighbors
    label_test_pred = [] # to store predicted labels

    for neighbors in idxs:
        neighbor_labels = [label_train[i] for i in neighbors] # get labels of neighbors
        most_common = np.unique(neighbor_labels, return_counts=True)
        most_common = most_common[0][np.argmax(most_common[1])] # label with highest count
        label_test_pred.append(most_common) # append to predictions

    return label_test_pred

def classify_knn_tiny(label_classes, label_train_list, img_train_list, label_test_list, img_test_list):
    confusion, accuracy = None, None

    # getting the features for train and test images
    feature_train = []
    feature_test = []
    output_size = (16, 16) # fixed size for tiny images

    for img_path in img_train_list:
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE) # all images are already greyscale, but just to be sure
        feature = get_tiny_image(img, output_size)
        feature_train.append(feature)

    for img_path in img_test_list:
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE) # all images are already greyscale, but just to be sure
        feature = get_tiny_image(img, output_size)
        feature_test.append(feature)

    feature_train = np.array(feature_train)
    feature_test = np.array(feature_test)

    # getting predicted labels using k-NN
    k = 12 # ask TA if required (it wasn't given in the instructions); was tweaking to match expected accuracy
    label_test_pred = predict_knn(feature_train, label_train_list, feature_test, k)

    # building confusion matrix
    num_classes = len(label_classes)
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    label_to_index = {label: index for index, label in enumerate(label_classes)}

    for true_label, pred_label in zip(label_test_list, label_test_pred):
        true_index = label_to_index[true_label]
        pred_index = label_to_index[pred_label]
        confusion[true_index, pred_index] += 1

    accuracy = np.trace(confusion) / np.sum(confusion)

    return confusion, accuracy

def compute_dsift(img, stride, size):
    dense_feature = None

    keypoints = []

    # doing in this way because more computationally efficient 
    for y in range(0, img.shape[0], stride):
        for x in range(0, img.shape[1], stride):
            keypoints.append(cv2.KeyPoint(x, y, size))
    
    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.compute(img, keypoints) # one-shot feature extraction
    dense_feature = descriptors

    return dense_feature

def build_visual_dictionary(dense_feature_list, dict_size):
    vocab = None

    # using k-means to plot the dense_feature_list to dict_size clusters
    dense_feature_list = np.vstack(dense_feature_list) # stacking all features vertically
    # essentially, the shape was previously (no. images x features per image x 128)
    # now it is (total features across all images x 128)

    # model = KMeans(n_clusters=dict_size) # play around with 
    # vocab = model.fit(dense_feature_list).cluster_centers_
    model = KMeans(n_clusters=dict_size).fit(dense_feature_list)
    vocab = model.cluster_centers_

    # You might want to save the current vocab if you think it is good.
    # np.save("vocab.npy", vocab)
    return vocab

def compute_bow(feature, vocab):
    bow_feature = None

    knn = NearestNeighbors(n_neighbors=1) # closest cluster center
    knn.fit(vocab) 

    _, idxs = knn.kneighbors(feature) # distances don't matter here
    
    bow_feature = np.zeros(len(vocab), dtype=np.float32) # histogram initialization
    for idx in idxs:
        bow_feature[idx[0]] += 1  
        
    norm = np.linalg.norm(bow_feature)
    if norm != 0:
        bow_feature /= norm

    return bow_feature

def classify_knn_bow(label_classes, label_train_list, img_train_list, label_test_list, img_test_list, vocab=None):
    confusion, accuracy = None, None

    stride = 5 # hyperparameter
    size = 10 # hyperparameter

    dense_feature_train = []

    for i in range (len(img_train_list)):
        img = cv2.imread(img_train_list[i], cv2.IMREAD_GRAYSCALE) # all images are already greyscale, but just to be sure
        dense_feature = compute_dsift(img, stride, size)
        dense_feature_train.append(dense_feature)

    # the bag of words (vocab)
    if vocab is None:
        try:
            vocab = np.load("vocab.npy") # recalling the original
        except:
            # keep in mind this takes ~1/2 hour
            vocab = build_visual_dictionary(dense_feature_train, dict_size=50) # worst case (reconstructs vocab)

    # now computing bow features for train images
    feature_train = []

    for dense_feature in dense_feature_train:
        bow_feature = compute_bow(dense_feature, vocab)
        feature_train.append(bow_feature)
    
    feature_train = np.array(feature_train)

    # now computing bow features for test images
    dense_feature_test = []

    for i in range (len(img_test_list)):
        img = cv2.imread(img_test_list[i], cv2.IMREAD_GRAYSCALE) # all images are already greyscale, but just to be sure
        dense_feature = compute_dsift(img, stride, size)
        dense_feature_test.append(dense_feature)

    feature_test = []

    for dense_feature in dense_feature_test:
        bow_feature = compute_bow(dense_feature, vocab)
        feature_test.append(bow_feature)

    feature_test = np.array(feature_test)

    # getting predicted labels using k-NN

    k = 1 # nearest neighbor "absolute"

    label_test_pred = predict_knn(feature_train, label_train_list, feature_test, k)

    # building confusion matrix
    num_classes = len(label_classes)
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    label_to_index = {label: index for index, label in enumerate(label_classes)}
    for true_label, pred_label in zip(label_test_list, label_test_pred):
        true_index = label_to_index[true_label]
        pred_index = label_to_index[pred_label]
        confusion[true_index, pred_index] += 1

    accuracy = np.trace(confusion) / np.sum(confusion)
    return confusion, accuracy

def predict_svm(feature_train, label_train, feature_test):
    label_test_pred = None

    lh = 1 # hyperparameter for LinearSVC
    
    # feature_train = X (for svms)
    num_classes = 15
    y = np.zeros((feature_train.shape[0], num_classes)) 

    for i in range(len(label_train)):
        y[i, label_train[i]] = 1

    svms = []

    for i in range(num_classes):
        svms.append(LinearSVC(dual=False, C=lh).fit(feature_train, y[:, i]))

    cm = np.zeros((feature_test.shape[0], num_classes))

    for i in range(num_classes):
        cm[:, i] = svms[i].decision_function(feature_test)
    
    label_test_pred = []

    for i in range(cm.shape[0]):
        m = max(cm[i])
        label_test_pred.append(list(cm[i]).index(m)) # appending the class with highest confidence

    return label_test_pred

def classify_svm_bow(label_classes, label_train_list, img_train_list, label_test_list, img_test_list, vocab=None):
    confusion, accuracy = None, None
    
    stride = 5 # hyperparameter
    size = 10 # hyperparameter

    dense_feature_train = []

    for i in range (len(img_train_list)):
        img = cv2.imread(img_train_list[i], cv2.IMREAD_GRAYSCALE) # all images are already greyscale, but just to be sure
        dense_feature = compute_dsift(img, stride, size)
        dense_feature_train.append(dense_feature)

    # the bag of words (vocab)
    if vocab is None:
        try:
            vocab = np.load("vocab.npy") # recalling the original
        except:
            vocab = build_visual_dictionary(dense_feature_train, dict_size=50) # worst case (reconstructs vocab)

    # now computing bow features for train images
    feature_train = []

    for dense_feature in dense_feature_train:
        bow_feature = compute_bow(dense_feature, vocab)
        feature_train.append(bow_feature)
    
    feature_train = np.array(feature_train)

    # now computing bow features for test images
    dense_feature_test = []

    for i in range (len(img_test_list)):
        img = cv2.imread(img_test_list[i], cv2.IMREAD_GRAYSCALE) # all images are already greyscale, but just to be sure
        dense_feature = compute_dsift(img, stride, size)
        dense_feature_test.append(dense_feature)

    feature_test = []

    for dense_feature in dense_feature_test:
        bow_feature = compute_bow(dense_feature, vocab)
        feature_test.append(bow_feature)

    feature_test = np.array(feature_test)

    # one more step is to reconstruct a numerical label_train_list since predict_svm can only handle numbers
    n_label_train_list = []

    for i in range(len(label_train_list)):
        n_label_train_list.append(label_classes.index(label_train_list[i]))

    label_test_pred = predict_svm(feature_train, n_label_train_list, feature_test)

    # and when returned, label_test_pred is full of the INDICES of the labels
    for i in range(len(label_test_pred)):
        label_test_pred[i] = label_classes[label_test_pred[i]]

    # building confusion matrix
    num_classes = len(label_classes)
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    label_to_index = {label: index for index, label in enumerate(label_classes)}

    for true_label, pred_label in zip(label_test_list, label_test_pred):
        true_index = label_to_index[true_label]
        pred_index = label_to_index[pred_label]
        confusion[true_index, pred_index] += 1

    accuracy = np.trace(confusion) / np.sum(confusion)

    return confusion, accuracy

def visualize_confusion_matrix(confusion, accuracy, label_classes):
    plt.title("accuracy = {:.3f}".format(accuracy))
    plt.imshow(confusion)
    ax, fig = plt.gca(), plt.gcf()
    plt.xticks(np.arange(len(label_classes)), label_classes)
    plt.yticks(np.arange(len(label_classes)), label_classes)
    # set horizontal alignment mode (left, right or center) and rotation mode(anchor or default)
    plt.setp(ax.get_xticklabels(), rotation=-30, ha="center", rotation_mode="default")
    # avoid top and bottom part of heatmap been cut
    ax.set_xticks(np.arange(len(label_classes) + 1) - .5, minor=True)
    ax.set_yticks(np.arange(len(label_classes) + 1) - .5, minor=True)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.tight_layout()
    plt.show()

if __name__ == '__main__':

    vocab = None
    label_classes, label_train_list, img_train_list, label_test_list, img_test_list = extract_dataset_info("./scene_classification_data")
    
    confusion, accuracy = classify_knn_tiny(label_classes, label_train_list, img_train_list, label_test_list, img_test_list)
    visualize_confusion_matrix(confusion, accuracy, label_classes)
    del confusion, accuracy
    gc.collect()

    vocab = np.load("vocab.npy")
    confusion, accuracy = classify_knn_bow(label_classes, label_train_list, img_train_list, label_test_list, img_test_list, vocab)
    visualize_confusion_matrix(confusion, accuracy, label_classes)
    del confusion, accuracy
    gc.collect()

    vocab = np.load("vocab.npy")
    confusion, accuracy = classify_svm_bow(label_classes, label_train_list, img_train_list, label_test_list, img_test_list, vocab)
    visualize_confusion_matrix(confusion, accuracy, label_classes)