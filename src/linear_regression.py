import os
import numpy as np
import matplotlib.pyplot as plt


def least_squares(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve beta with pseudo-inverse."""
    beta = np.linalg.pinv(X) @ y
    return beta


def compute_loss(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> float:
    """Mean squared error."""
    pred = X @ beta
    return np.mean((pred - y) ** 2)


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    mse = np.mean((y_pred - y_true) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_pred - y_true))
    return mse, rmse, mae


def batch_gradient_descent(X: np.ndarray, y: np.ndarray, lr: float = 1e-7, epochs: int = 1000):
    beta = np.zeros(X.shape[1])
    loss_history = []
    n = X.shape[0]

    for _ in range(epochs):
        grad = (2 / n) * X.T @ (X @ beta - y)
        beta = beta - lr * grad
        loss_history.append(compute_loss(X, y, beta))

    return beta, loss_history


def stochastic_gradient_descent(X: np.ndarray, y: np.ndarray, lr: float = 1e-7, epochs: int = 10):
    beta = np.zeros(X.shape[1])
    n = X.shape[0]
    loss_history = []

    for _ in range(epochs):
        for i in range(n):
            xi = X[i]
            yi = y[i]
            grad = 2 * (xi @ beta - yi) * xi
            beta = beta - lr * grad

        loss_history.append(compute_loss(X, y, beta))

    return beta, loss_history


def mini_batch_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 1e-7,
    epochs: int = 100,
    batch_size: int = 16
):
    beta = np.zeros(X.shape[1])
    n = X.shape[0]
    loss_history = []

    for _ in range(epochs):
        for start in range(0, n, batch_size):
            end = start + batch_size
            Xb = X[start:end]
            yb = y[start:end]
            grad = (2 / len(Xb)) * Xb.T @ (Xb @ beta - yb)
            beta = beta - lr * grad

        loss_history.append(compute_loss(X, y, beta))

    return beta, loss_history


def save_loss_plot(loss_dict, save_path: str):
    plt.figure()
    for name, losses in loss_dict.items():
        plt.plot(losses, label=name)

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_prediction_plot(y_true, y_pred, title: str, save_path: str):
    plt.figure()
    plt.scatter(y_true, y_pred)
    plt.xlabel("True Price")
    plt.ylabel("Predicted Price")
    plt.title(title)

    min_val = min(y_true)
    max_val = max(y_true)
    plt.plot([min_val, max_val], [min_val, max_val], "r--")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def run_house_linear_regression(data_path: str, results_dir: str, models_dir: str = None):
    from src.data_preprocess import load_house_data, zscore_normalize, add_bias

    os.makedirs(results_dir, exist_ok=True)
    if models_dir is not None:
        os.makedirs(models_dir, exist_ok=True)

    X, y = load_house_data(data_path)
    X = zscore_normalize(X)
    X = add_bias(X)

    beta_ls = least_squares(X, y)
    y_pred_ls = X @ beta_ls
    save_prediction_plot(
        y,
        y_pred_ls,
        "Least Squares Prediction",
        os.path.join(results_dir, "least_squares_prediction.png"),
    )

    beta_bgd, loss_bgd = batch_gradient_descent(X, y)
    beta_sgd, loss_sgd = stochastic_gradient_descent(X, y)
    beta_mgd, loss_mgd = mini_batch_gradient_descent(X, y)

    save_loss_plot(
        {
            "BGD": loss_bgd,
            "SGD": loss_sgd,
            "Mini-batch": loss_mgd,
        },
        os.path.join(results_dir, "loss_curve.png"),
    )

    y_pred_bgd = X @ beta_bgd
    y_pred_sgd = X @ beta_sgd
    y_pred_mgd = X @ beta_mgd

    save_prediction_plot(y, y_pred_bgd, "BGD Prediction", os.path.join(results_dir, "bgd_prediction.png"))
    save_prediction_plot(y, y_pred_sgd, "SGD Prediction", os.path.join(results_dir, "sgd_prediction.png"))
    save_prediction_plot(
        y, y_pred_mgd, "Mini-batch Prediction", os.path.join(results_dir, "mini_batch_prediction.png")
    )

    mse_bgd, rmse_bgd, mae_bgd = calc_metrics(y, y_pred_bgd)
    mse_sgd, rmse_sgd, mae_sgd = calc_metrics(y, y_pred_sgd)
    mse_mgd, rmse_mgd, mae_mgd = calc_metrics(y, y_pred_mgd)

    metrics_text = f"""BGD MSE: {mse_bgd}
BGD RMSE: {rmse_bgd}
BGD MAE: {mae_bgd}

SGD MSE: {mse_sgd}
SGD RMSE: {rmse_sgd}
SGD MAE: {mae_sgd}

Mini-batch MSE: {mse_mgd}
Mini-batch RMSE: {rmse_mgd}
Mini-batch MAE: {mae_mgd}
"""

    with open(os.path.join(results_dir, "metrics.txt"), "w", encoding="utf-8") as f:
        f.write(metrics_text)

    if models_dir is not None:
        np.save(os.path.join(models_dir, "house_least_squares_beta.npy"), beta_ls)
        np.save(os.path.join(models_dir, "house_bgd_beta.npy"), beta_bgd)
        np.save(os.path.join(models_dir, "house_sgd_beta.npy"), beta_sgd)
        np.save(os.path.join(models_dir, "house_mini_batch_beta.npy"), beta_mgd)

    print("House linear regression task finished.")
    print(f"Results saved to: {results_dir}")
    if models_dir is not None:
        print(f"Model parameters saved to: {models_dir}")
