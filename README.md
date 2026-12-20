
<div align="center">

# Mathematics for Machine Learning

### Mathematical Foundations & Machine Learning Exercises

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" />
</p>

</div>

---

## Exercises

This repository contains implementations and experiments developed as part of the Mathematics for Machine Learning course.

The goal is to explore mathematical concepts, understand their applications in machine learning, and implement fundamental algorithms.

## 1. Principal Component Analysis (PCA)

### Objective

Implement PCA and fundamental linear algebra operations from scratch, then apply dimensionality reduction to handwritten digit images.

The objective is to reduce the dimensionality of the dataset while preserving as much information (variance) as possible.

### Results

**Explained Variance**

21 principal components are sufficient to retain at least 90% of the total variance, reducing the dimensionality from 64 to 21.

<p align="center">
  <img src="task5b_explained_variance.png" width="75%" alt="PCA explained variance">
</p>

**Principal Component Projection**

Projecting the handwritten digits onto PC1 and PC2 reveals clusters and overlaps between different digit classes. Some digits are more distinguishable than others, even though PCA does not use class labels.

<p align="center">
  <img src="task5c_pc_scatter.png" width="75%" alt="PCA projection">
</p>

**Image Reconstruction**

Reconstructing images with different numbers of principal components demonstrates the trade-off between dimensionality reduction and information preservation. Increasing the number of components improves image quality and retains more details.

<p align="center">
  <img src="task5d_reconstructions.png" width="85%" alt="PCA image reconstruction">
</p>

---

<div align="center">

**Mathematics for Machine Learning**

</div>
