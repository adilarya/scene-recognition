# Scene Recognition  
This project implements a classical computer vision pipeline for **scene classification** using three methods:

- **Tiny Image + kNN**
- **Bag-of-Words (BoW) + kNN**
- **Bag-of-Words (BoW) + Linear SVM**

The task is to classify images across **15 scene categories** (e.g., Kitchen, Coast, Forest).  
The dataset structure and tasks follow the official Project 3 specification.

---

## Overview

This project builds three visual recognition systems:

### **1. Tiny Image + kNN**
- Resize each image to a fixed resolution (e.g., 16×16)
- Normalize to zero mean / unit length
- Classify using **k-Nearest Neighbors**

### **2. Dense SIFT + Bag-of-Words**
- Extract dense SIFT descriptors via OpenCV SIFT
- Build a **visual dictionary** (cluster centers using KMeans)
- Compute **BoW histograms**
- Classify with **kNN**

NOTE: Building the visual dictionary can take **30+ minutes** depending on parameters.

### **3. BoW + Linear SVM**
- Same BoW features as above
- Train 15 binary one-vs-rest linear SVMs
- Assign labels based on max confidence

---

## Running the Project

### **Extract Dataset Info**
The dataset paths in train/test text files use Windows formatting.  
The helper function handles this automatically:

```python
label_classes, label_train, img_train, label_test, img_test = extract_dataset_info(data_path)
```

---

## Results

### **Tiny Image + kNN**
*(Confusion matrix)*  
![Confusion Matrix](results/Figure_1.png)

### **Bag-of-Words + kNN**
*(Confusion matrix)*  
![Confusion Matrix](results/Figure_2.png)

### **Bag-of-Words + SVM**
*(Confusion matrix)*  
![Confusion Matrix](results/Figure_3.png)

Figures are included in the repo.

---

## Important Note About Visual Vocabulary

Inside `main`, the BoW classifier attempts to load an existing vocabulary:

```python
vocab = np.load("vocab.npy")
```

If users want to **build their own vocabulary from scratch**, they can simply:

### **Comment out that line**, like this:

```python
# vocab = np.load("vocab.npy")
```

If no vocabulary file is found, the code will automatically call:

```python
vocab = build_visual_dictionary(...)
```

**Warning:**  
Building a vocabulary takes **~30 minutes** (default KMeans parameters: 300 iterations, n_init=10).

---

## Implemented Functions (High-Level Summary)

### Tiny Image Pipeline
- `get_tiny_image` – resize and normalize
- `predict_knn` – kNN label prediction
- `classify_knn_tiny` – full tiny-image classifier

### Bag-of-Words Pipeline
- `compute_dsift` – dense SIFT extraction
- `build_visual_dictionary` – KMeans clustering to build vocab
- `compute_bow` – histogram based on nearest visual word
- `classify_knn_bow` – BoW + kNN classifier

### BoW + Linear SVM
- `predict_svm` – 15 one-vs-rest SVMs
- `classify_svm_bow` – full classifier using BoW + SVM