import os
from dataclasses import dataclass
from typing import Optional
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KDTree, KNeighborsClassifier
from src.data_preprocess import prepare_titanic_numeric

def knn_predict_vectorized(X_train, y_train, X_test, k):
    test_sq = np.sum(X_test ** 2, axis=1, keepdims=True)
    train_sq = np.sum(X_train ** 2, axis=1)
    dist_sq = test_sq + train_sq - 2 * (X_test @ X_train.T)
    dist_sq = np.maximum(dist_sq, 0.0)
    idx = np.argpartition(dist_sq, kth=k - 1, axis=1)[:, :k]
    neighbor_labels = y_train[idx]
    return (neighbor_labels.mean(axis=1) >= 0.5).astype(int)

@dataclass
class KDNode:
    point: np.ndarray
    label: int
    index: int
    axis: int
    depth: int
    left: Optional["KDNode"] = None
    right: Optional["KDNode"] = None

def build_kdtree(points, labels, indices, depth=0):
    if len(points) == 0: return None
    k = points.shape[1]; axis = depth % k
    order = np.argsort(points[:, axis], kind="mergesort")
    points = points[order]; labels = labels[order]; indices = indices[order]
    mid = len(points) // 2
    node = KDNode(point=points[mid], label=int(labels[mid]), index=int(indices[mid]), axis=axis, depth=depth)
    node.left = build_kdtree(points[:mid], labels[:mid], indices[:mid], depth + 1)
    node.right = build_kdtree(points[mid + 1:], labels[mid + 1:], indices[mid + 1:], depth + 1)
    return node

def collect_tree_lines(node, max_depth=3):
    lines = []
    def _walk(cur):
        if cur is None or cur.depth > max_depth: return
        axis_name = "Age" if cur.axis == 0 else "Fare"
        lines.append(f"depth={cur.depth}, axis={axis_name}, train_idx={cur.index}, point=({cur.point[0]:.3f}, {cur.point[1]:.3f}), label={cur.label}")
        _walk(cur.left); _walk(cur.right)
    _walk(node); return lines

def evaluate_kdtree(X_train_kd, y_train, X_test_kd, y_test, k_neighbors=5):
    tree = KDTree(X_train_kd, leaf_size=2)
    dist, ind = tree.query(X_test_kd, k=k_neighbors)
    neighbor_labels = y_train[ind]
    preds = (neighbor_labels.mean(axis=1) >= 0.5).astype(int)
    acc = float(np.mean(y_test == preds))
    return dist, ind, neighbor_labels, preds, acc

def save_knn_accuracy_plot(knn_results, save_path):
    ks = [k for k, _ in knn_results]; accs = [acc for _, acc in knn_results]
    plt.figure(); plt.plot(ks, accs, marker="o"); plt.xlabel("k"); plt.ylabel("Test Accuracy"); plt.title("Titanic KNN Accuracy Curve"); plt.grid(True); plt.tight_layout()
    plt.savefig(save_path, dpi=200); plt.close()

def run_titanic_knn(train_path, test_path, results_dir, models_dir=None):
    os.makedirs(results_dir, exist_ok=True)
    data = prepare_titanic_numeric(train_path, test_path)
    X_train_scaled = data["X_train_scaled"]; X_test_scaled = data["X_test_scaled"]; y_train = data["y_train"]; y_test = data["y_test"]
    X_train_kd_scaled = data["X_train_kd_scaled"]; X_test_kd_scaled = data["X_test_kd_scaled"]
    knn_results = []
    for k in range(3, 11):
        y_pred = knn_predict_vectorized(X_train_scaled, y_train, X_test_scaled, k)
        knn_results.append((k, float(np.mean(y_test == y_pred))))
    best_k, best_acc = max(knn_results, key=lambda x: x[1])
    save_knn_accuracy_plot(knn_results, os.path.join(results_dir, "knn_accuracy_curve.png"))
    kd_indices = np.arange(len(X_train_kd_scaled)); kd_root = build_kdtree(X_train_kd_scaled, y_train, kd_indices, depth=0)
    tree_lines = collect_tree_lines(kd_root, max_depth=3)
    dist, ind, neighbor_labels, kd_preds, kd_acc = evaluate_kdtree(X_train_kd_scaled, y_train, X_test_kd_scaled, y_test, k_neighbors=5)
    with open(os.path.join(results_dir, "kdtree_tree_preview.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(tree_lines))
    with open(os.path.join(results_dir, "kdtree_5nn_results.csv"), "w", encoding="utf-8") as f:
        f.write("test_index,true_label,neighbor_labels,neighbor_indices,prediction,correct\n")
        for i in range(len(y_test)):
            f.write(f'{i},{int(y_test[i])},"{neighbor_labels[i].tolist()}","{ind[i].tolist()}",{int(kd_preds[i])},{bool(kd_preds[i] == y_test[i])}\n')
    with open(os.path.join(results_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write("===== KNN测试准确率 =====\n")
        for k, acc in knn_results: f.write(f"k={k}, test_accuracy={acc:.6f}\n")
        f.write(f"\n最优k值: {best_k}\n最高测试准确率: {best_acc:.6f}\n")
        f.write(f"\nKD-tree测试准确率（Age、Fare，5近邻投票）: {kd_acc:.6f}\n")

IMAGE_SIZE = (32, 32); K = 5; USE_PCA = True; PCA_DIM = 120; ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

def get_split_dirs(dataset_root):
    train_dir = os.path.join(dataset_root, "train"); test_dir = os.path.join(dataset_root, "test")
    if not os.path.isdir(train_dir) or not os.path.isdir(test_dir): raise FileNotFoundError(f"Missing train/test folders under: {dataset_root}")
    train_class_dirs = sorted([os.path.join(train_dir, p) for p in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, p))])
    test_class_dirs = sorted([os.path.join(test_dir, p) for p in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, p))])
    train_names = [os.path.basename(p) for p in train_class_dirs]; test_names = [os.path.basename(p) for p in test_class_dirs]
    if train_names != test_names: raise ValueError(f"train and test class folders do not match.\ntrain: {train_names}\ntest: {test_names}")
    return train_class_dirs, test_class_dirs, train_names

def load_images_from_dirs(class_dirs, class_to_idx):
    images = []; labels = []
    for class_dir in class_dirs:
        class_name = os.path.basename(class_dir); label = class_to_idx[class_name]
        img_files = sorted([os.path.join(class_dir, p) for p in os.listdir(class_dir) if os.path.isfile(os.path.join(class_dir, p)) and os.path.splitext(p)[1].lower() in ALLOWED_EXTS])
        for img_path in img_files:
            img = Image.open(img_path).convert("L").resize(IMAGE_SIZE)
            images.append(np.array(img, dtype=np.uint8)); labels.append(label)
    return np.array(images), np.array(labels, dtype=np.int64)

def extract_hog_features(images):
    from skimage.feature import hog
    feats = []
    for img in images:
        feats.append(hog(img, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True))
    return np.array(feats, dtype=np.float32)

def flatten_raw_pixels(images):
    return images.reshape(images.shape[0], -1).astype(np.float32) / 255.0

def apply_pca(X_train, X_test, n_components):
    pca = PCA(n_components=min(n_components, X_train.shape[0], X_train.shape[1]), random_state=42)
    return pca.fit_transform(X_train), pca.transform(X_test), pca

def run_knn_experiment(name, X_train, y_train, X_test, y_test, class_names):
    knn = KNeighborsClassifier(n_neighbors=K, metric="euclidean")
    knn.fit(X_train, y_train); y_pred = knn.predict(X_test)
    return accuracy_score(y_test, y_pred), confusion_matrix(y_test, y_pred), classification_report(y_test, y_pred, target_names=class_names, digits=4)

def run_cifar10_hog_knn(dataset_root, results_dir, models_dir=None):
    os.makedirs(results_dir, exist_ok=True)
    train_class_dirs, test_class_dirs, class_names = get_split_dirs(dataset_root)
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    X_train_img, y_train = load_images_from_dirs(train_class_dirs, class_to_idx); X_test_img, y_test = load_images_from_dirs(test_class_dirs, class_to_idx)
    X_train_hog = extract_hog_features(X_train_img); X_test_hog = extract_hog_features(X_test_img)
    if USE_PCA:
        X_train_hog_use, X_test_hog_use, _ = apply_pca(X_train_hog, X_test_hog, PCA_DIM); hog_name = "HOG + PCA + KNN"
    else:
        X_train_hog_use, X_test_hog_use = X_train_hog, X_test_hog; hog_name = "HOG + KNN"
    hog_acc, hog_cm, hog_report = run_knn_experiment(hog_name, X_train_hog_use, y_train, X_test_hog_use, y_test, class_names)
    X_train_raw = flatten_raw_pixels(X_train_img); X_test_raw = flatten_raw_pixels(X_test_img)
    raw_acc, raw_cm, raw_report = run_knn_experiment("Raw Pixels (1024-dim) + KNN", X_train_raw, y_train, X_test_raw, y_test, class_names)
    with open(os.path.join(results_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(f"HOG 方案准确率: {hog_acc:.4f}\n原始像素方案准确率: {raw_acc:.4f}\n\nHOG Confusion Matrix:\n{hog_cm}\n\nHOG Classification Report:\n{hog_report}\n\nRaw Pixels Confusion Matrix:\n{raw_cm}\n\nRaw Pixels Classification Report:\n{raw_report}")
