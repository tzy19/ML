import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.data_preprocess import load_titanic_train_test, prepare_titanic_xy, minmax_scale_train_test, load_mnist_01_from_zip

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def compute_loss(y_true, y_pred, w, lambda_reg):
    n = len(y_true)
    ce_loss = -np.mean(y_true * np.log(y_pred + 1e-8) + (1 - y_true) * np.log(1 - y_pred + 1e-8))
    l2_loss = (lambda_reg / (2 * n)) * np.sum(w ** 2)
    return ce_loss + l2_loss

def mini_batch_logistic_regression(X_train, y_train, X_test, y_test, learning_rate=0.01, lambda_reg=0.01, batch_size=32, epochs=1000):
    n_samples, n_features = X_train.shape
    w = np.zeros(n_features); b = 0.0; loss_history = []; test_acc_history = []
    for _ in range(epochs):
        shuffled_indices = np.random.permutation(n_samples)
        X_shuffled = X_train[shuffled_indices]; y_shuffled = y_train[shuffled_indices]
        for i in range(0, n_samples, batch_size):
            end = min(i + batch_size, n_samples)
            X_batch = X_shuffled[i:end]; y_batch = y_shuffled[i:end]
            batch_size_actual = end - i
            z = np.dot(X_batch, w) + b; y_pred_batch = sigmoid(z)
            dw = (1 / batch_size_actual) * np.dot(X_batch.T, (y_pred_batch - y_batch)) + (lambda_reg / n_samples) * w
            db = (1 / batch_size_actual) * np.sum(y_pred_batch - y_batch)
            w -= learning_rate * dw; b -= learning_rate * db
        y_train_pred = sigmoid(np.dot(X_train, w) + b)
        loss_history.append(compute_loss(y_train, y_train_pred, w, lambda_reg))
        y_test_pred = sigmoid(np.dot(X_test, w) + b)
        y_test_pred_class = (y_test_pred >= 0.5).astype(int)
        test_acc_history.append(np.mean(y_test_pred_class == y_test))
    return w, b, loss_history, test_acc_history, y_test_pred_class

def save_curve(values, save_path, title, xlabel, ylabel):
    plt.figure(figsize=(8, 4))
    plt.plot(values)
    plt.xlabel(xlabel); plt.ylabel(ylabel); plt.title(title); plt.grid(True); plt.tight_layout()
    plt.savefig(save_path, dpi=200); plt.close()

def run_titanic_logistic_regression(train_path, test_path, results_dir, models_dir):
    os.makedirs(results_dir, exist_ok=True); os.makedirs(models_dir, exist_ok=True)
    train_df, test_df = load_titanic_train_test(train_path, test_path)
    X_train, y_train, X_test, y_test, feature_cols = prepare_titanic_xy(train_df, test_df)
    X_train_scaled, X_test_scaled, scaler = minmax_scale_train_test(X_train, X_test)
    sklearn_model = LogisticRegression(max_iter=1000, random_state=42)
    sklearn_model.fit(X_train_scaled, y_train)
    y_pred_train_sklearn = sklearn_model.predict(X_train_scaled)
    y_pred_sklearn = sklearn_model.predict(X_test_scaled)
    accuracy_train_sklearn = accuracy_score(y_train, y_pred_train_sklearn)
    accuracy_test_sklearn = accuracy_score(y_test, y_pred_sklearn)
    w, b, loss_history, test_acc_history, y_pred_hand = mini_batch_logistic_regression(X_train_scaled, y_train, X_test_scaled, y_test, learning_rate=0.05, lambda_reg=0.01, batch_size=32, epochs=1000)
    save_curve(loss_history, os.path.join(results_dir, "logistic_loss_curve.png"), "Mini-Batch Gradient Descent Loss Curve", "Epochs", "Loss")
    save_curve(test_acc_history, os.path.join(results_dir, "logistic_test_accuracy_curve.png"), "Mini-Batch Test Accuracy Curve", "Epochs", "Accuracy")
    with open(os.path.join(results_dir, "logistic_metrics.txt"), "w", encoding="utf-8") as f:
        f.write(f"===== sklearn逻辑回归结果 =====\n训练集准确率: {accuracy_train_sklearn:.4f}\n测试集准确率: {accuracy_test_sklearn:.4f}\n\n===== 手写逻辑回归结果 =====\n测试集准确率: {float(np.mean(y_pred_hand == y_test)):.4f}\n")
    joblib.dump({"model": sklearn_model, "scaler": scaler, "feature_cols": feature_cols}, os.path.join(models_dir, "titanic_logistic_sklearn.joblib"))

def extract_hog_features(images):
    feats = []
    for img in images:
        feats.append(hog(img, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2), block_norm='L2-Hys', visualize=False, feature_vector=True))
    return np.array(feats, dtype=np.float32)

def compute_simple_loss(X, y, w):
    p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -50, 50)))
    eps = 1e-12
    return -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))

def train_simple_logistic(X, y, lr=0.1, epochs=80):
    w = np.zeros(X.shape[1], dtype=np.float64); losses = []; n = X.shape[0]
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -50, 50)))
        grad = (X.T @ (p - y)) / n
        w -= lr * grad
        losses.append(compute_simple_loss(X, y, w))
    return w, losses

def predict_simple(X, w, threshold=0.5):
    prob = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -50, 50)))
    return (prob >= threshold).astype(np.int32), prob

def save_confusion_plot(cm, path):
    plt.figure(figsize=(4.6, 4.2))
    plt.imshow(cm, cmap='Blues')
    plt.title('Confusion Matrix'); plt.xlabel('Predicted label'); plt.ylabel('True label')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha='center', va='center')
    plt.xticks([0, 1], ['0', '1']); plt.yticks([0, 1], ['0', '1']); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()

def run_mnist_hog_logistic(zip_path, results_dir, models_dir):
    os.makedirs(results_dir, exist_ok=True); os.makedirs(models_dir, exist_ok=True)
    images, labels = load_mnist_01_from_zip(zip_path)
    X = extract_hog_features(images)
    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42, stratify=labels)
    scaler = StandardScaler(); X_train = scaler.fit_transform(X_train); X_test = scaler.transform(X_test)
    X_train = np.hstack([np.ones((X_train.shape[0], 1)), X_train]); X_test = np.hstack([np.ones((X_test.shape[0], 1)), X_test])
    w, losses = train_simple_logistic(X_train, y_train, lr=0.1, epochs=80)
    train_pred, _ = predict_simple(X_train, w); test_pred, _ = predict_simple(X_test, w)
    train_acc = accuracy_score(y_train, train_pred); test_acc = accuracy_score(y_test, test_pred); cm = confusion_matrix(y_test, test_pred)
    save_curve(losses, os.path.join(results_dir, "loss_curve.png"), "HOG + Logistic Regression Loss Curve", "Epoch", "Binary Cross-Entropy Loss")
    save_confusion_plot(cm, os.path.join(results_dir, "confusion_matrix.png"))
    with open(os.path.join(results_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(["Task: HOG + Logistic Regression for MNIST 0/1 Classification", f"Total samples: {len(labels)}", f"HOG feature shape: {X.shape}", f"Train accuracy: {train_acc:.6f}", f"Test accuracy: {test_acc:.6f}", f"Confusion matrix:\n{cm}"]))
    joblib.dump({"weights": w, "scaler": scaler}, os.path.join(models_dir, "mnist_hog_logistic.joblib"))
