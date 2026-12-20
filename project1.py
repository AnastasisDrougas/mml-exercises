"""
Project 1 - Linear Algebra for ML  |  STARTER CODE  (Part B, 4 points)

Student name: AnastasiosDrougas  Student ID: it2024023
Mathematics for Machine Learning, DIT / Harokopio University of Athens.

Part B builds a small toolbox with exactly what PCA needs, then uses it on
handwritten digits:
  Task 1  dot, norm, matvec, matmul             (from scratch)
  Task 2  center, covariance                    (from scratch)
  Task 3  top_k_eigen                         (with np.linalg.eigh)
  Task 4  pca, reconstruct                      (built from Tasks 1-3)
  Task 5  PCA on the digits data set
  Task 6  written questions (report.pdf)

HOW TO WORK
- Run it cell by cell (VS Code / Spyder "# %%" cells, or paste into Jupyter).
- Fill in every block marked  # TODO  and delete the  raise NotImplementedError.
- Each task ends with an OPTIONAL cell that runs your functions on the
  Part A numbers (Exercises 1, 5, 9, 10): compare the printed output with
  your hand answers. The submitted file must run top to bottom without errors.
- Figures are saved as PNG files next to this script: put them in report.pdf.

RULES FOR "FROM SCRATCH" FUNCTIONS (Tasks 1-2)
- Allowed: Python loops, indexing/slicing, + - * /, np.sqrt, np.zeros,
  .T (transpose) and any function you wrote earlier in this file.
- NOT allowed: @, np.dot, np.matmul, np.mean, np.cov, np.linalg.*
  (except where a cell says otherwise).
- Task 3 uses np.linalg.eigh. Tasks 4-5 use only your toolbox.

Convention (same as the Lecture 5 lab): a data matrix X is D x N,
rows = features, columns = data points.
"""
from unittest import result

# %% 0. Setup
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(2026)


# =============================================================================
# TASK 1 - Basic operations, FROM SCRATCH                          
# =============================================================================

# %% 1. Basic operations
def dot(u, v):
    """Dot product of two 1-D arrays of equal length."""

    if len(u) != len(v):
        raise ValueError("Arrays must have the same length.")

    result = 0
    for i in range(len(u)):
        result += u[i] * v[i]
    return result


def norm(u):
    """Euclidean (L2) norm of a 1-D array."""

    result = 0
    for i in range(len(u)):
        result += np.power(u[i],2)
    sqrt_result = np.sqrt(result)

    return sqrt_result



def matvec(A, x):
    """A (m x n) times x (n,) -> (m,). Entry i is (row i of A) . x."""

    if len(A[0]) != len(x):
        raise ValueError("Incompatible dimensions")

    result = []
    for i in range(len(A)):
        total = 0
        for j in range(len(x)):
            total += A[i][j] * x[j]
        result.append(total)

    return result


def matmat(A, B):
    """A (m x n) times B (n x p) -> (m x p)."""

    if len(A[0]) != len(B):
        raise ValueError("Incompatible dimensions")

    result = []
    for i in range(len(A)):
        row = []
        for j in range(len(B[0])):
            total = 0
            for k in range(len(B)):
                total += A[i][k] * B[k][j]

            row.append(total)

        result.append(row)
    return result




# %% 1. Optional: try it on Exercises 1 and 5
u = np.array([1, 2, 3])
v =  v = np.array([3, 0, 4])
print("Exercise 1: u . v =", dot(u, v), "| ||u|| =", norm(u), "| ||v|| =", norm(v))

W5 = W = np.array([
    [1, -1, 2],
    [0,  3, 1]
])
X5 = X = np.array([
    [ 2, 0, 1],
    [ 1, 1, 0],
    [-1, 2, 1]
])
print("Exercise 5: W X =\n", matmat(W5, X5))


# =============================================================================
# TASK 2 - Centring and covariance, FROM SCRATCH
# =============================================================================

# %% 2. Centring and covariance
def center(X):
    """Return (mean, A): mean is D x 1 (one mean per row), A = X - mean."""

    D,N = X.shape
    mean = np.zeros((D,1))

    for i in range(D):
        total = 0

        for j in range(N):
            total += X[i][j]

        mean[i][0] = total / N

    A = np.zeros((D,N))
    for i in range(D):
        for j in range(N):
            A[i][j] = X[i][j] - mean[i][0]
    return mean, A


def covariance(A):
    """Covariance of CENTRED data A (D x N): C = A A^T / (N - 1), via matmul."""
    # TODO: one line, using your matmul and A.T
    raise NotImplementedError


# %% 2. Optional: try it on Exercise 9
X9 = # TODO: define matrix of Part A - exercise 9
mean10, A9 = center(X9)
C9 = covariance(A10)
print("Exercise 9: mean =", mean9.ravel(), "\nA =\n", A9, "\nC =\n", C9)


# =============================================================================
# TASK 3 - Eigenvalues and eigenvectors with np.linalg.eigh
# =============================================================================

# %% 3. Eigen-decomposition
def top_k_eigen(C, k):
    """Top-k eigenpairs of a SYMMETRIC matrix C.

    np.linalg.eigh returns the eigenvalues in ASCENDING order and the
    eigenvectors as columns. Sort them so the largest comes first.
    Returns (eigvals of shape (k,), V of shape (D, k), eigenvectors as columns).
    """
    # TODO: call np.linalg.eigh(C) (ascending order!), sort in DESCENDING order
    #       with np.argsort, keep the first k eigenvalues and eigenvector columns.
    raise NotImplementedError


# %% 3. Optional: try it on Exercises of part A
vals_8, V8 = top_k_eigen(np.array([[5, 2], [2, 2.0]]), 2)
print("Exercise 8: eigenvalues =", vals, "\neigenvectors (columns) =\n", V8)
vals9, V9 = top_k_eigen(C9, 2)
print("Exercise 9: eigenvalues =", vals9, "\neigenvectors (columns) =\n", V9)


# =============================================================================
# TASK 4 - Put it together: pca and reconstruct
# =============================================================================

# %% 4. PCA
def pca(X, k):
    """PCA of X (D x N) with k components, using ONLY your toolbox.

    Returns (mean, W, eigvals, Y, total_var):
      mean      D x 1   feature means
      W         D x k   top-k eigenvectors of the covariance (columns)
      eigvals   (k,)    their eigenvalues, largest first
      Y         k x N   the projected data  W^T A
      total_var float   total variance = trace of the covariance matrix
    """
    # TODO: center -> covariance -> top_k_eigen -> Y = W^T A (your matmul) -> total_var = trace of C
    raise NotImplementedError


def reconstruct(Y, W, mean):
    """Map projected data back to D dimensions: X_hat = W Y + mean."""
    # TODO: one line, using your matmul
    raise NotImplementedError


# =============================================================================
# TASK 5 - PCA on handwritten digits
# =============================================================================

# %% 5a. Data and PCA with k = 30 (takes a few seconds: your loops at work)
digits = load_digits()
X = digits.data.T.astype(float)        # 64 x 1797, pixel values 0..16
labels = digits.target
D, N = X.shape
K = 30
mean, W, eigvals, Y, total_var = pca(X, K)

print("top-5 eigenvalues:", eigvals[:5])

# %% 5b. Explained variance
# TODO: cum[k-1] = fraction of the total variance kept by the first k components
#       (np.cumsum is allowed); k90 = smallest k with cum >= 0.90.
cum = None
k90 = None
print(f"PC1 explains {100*eigvals[0]/total_var:.1f}%; 90% needs k = {k90}")

fig, ax = plt.subplots(figsize=(6, 3.5))
ks = np.arange(1, K + 1)
ax.bar(ks, eigvals / total_var, color="C0", label="per component")
ax.plot(ks, cum, color="C1", marker=".", label="cumulative")
ax.axhline(0.90, color="grey", ls="--", lw=0.8)
ax.set_xlabel("principal component k"); ax.set_ylabel("fraction of variance")
ax.set_title(f"Task 5b - explained variance (90% at k = {k90})"); ax.legend()
fig.tight_layout(); fig.savefig("task5b_explained_variance.png", dpi=150); plt.show()

# %% 5c. 2-D view: the first two rows of Y
fig, ax = plt.subplots(figsize=(6, 5))
sc = ax.scatter(Y[0], Y[1], c=labels, cmap="tab10", s=8)
for d in range(10):
    cx, cy = Y[:2, labels == d].mean(axis=1)
    ax.text(cx, cy, str(d), fontsize=14, weight="bold", ha="center", va="center")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("Task 5c - digits in PC1/PC2")
fig.colorbar(sc, ax=ax, ticks=range(10))
fig.tight_layout(); fig.savefig("task5c_pc_scatter.png", dpi=150); plt.show()

# %% 5d. Reconstructions with k = 2, 5, 10, 20, 30 components
k_list = [2, 5, 10, 20, 30]
show = [0, 1, 2, 3, 4]
fig, axes = plt.subplots(len(show), len(k_list) + 1, figsize=(8, 7))
for c_, k in enumerate([None] + k_list):
    X_img = X if k is None else reconstruct(Y[:k], W[:, :k], mean)
    for r_, idx in enumerate(show):
        axes[r_, c_].imshow(X_img[:, idx].reshape(8, 8), cmap="gray", vmin=0, vmax=16)
        axes[r_, c_].axis("off")
    axes[0, c_].set_title("original" if k is None else f"k = {k}")
fig.tight_layout(); fig.savefig("task5d_reconstructions.png", dpi=150); plt.show()


# =============================================================================
# TASK 6 - Written questions: answer in report.pdf                (6 points)
# =============================================================================
# Q1. How many components keep 90% of the variance? How many numbers per
#     image is that, compared with 64?
# Q2. Which digits are well separated in the PC1/PC2 plot and which overlap?
#     PCA never saw the labels - why can it still separate some of them?
# Q3. Why must the data be centred before computing the covariance? What
#     would the first "principal component" describe if you did not centre?
# Q4. Here N = 1797 and D = 64. Why do we find eigenvectors of the 64 x 64
#     matrix A A^T and not of the 1797 x 1797 matrix A^T A? (Count entries.)
