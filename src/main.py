import argparse
import os
from src.linear_regression import run_house_linear_regression
from src.logistic_regression import run_titanic_logistic_regression, run_mnist_hog_logistic
from src.knn import run_titanic_knn, run_cifar10_hog_knn
from src.svm import run_titanic_svm

def main():
    parser = argparse.ArgumentParser(description="ML Project Main Entry")
    parser.add_argument("--algo", type=str, required=True, help="linear / knn / logistic / svm")
    parser.add_argument("--data", type=str, required=True, help="house / titanic / mnist / cifar10")
    parser.add_argument("--process", type=str, default="run", help="run / train / test")
    parser.add_argument("--project_root", type=str, default=".", help="Project root path")
    args = parser.parse_args()
    project_root = os.path.abspath(args.project_root)
    data_root = os.path.join(project_root, "data")
    results_root = os.path.join(project_root, "results")
    models_root = os.path.join(project_root, "models")

    if args.algo == "linear" and args.data == "house":
        run_house_linear_regression(os.path.join(data_root, "house", "house_data.csv"), os.path.join(results_root, "house"), models_root)
    elif args.algo == "logistic" and args.data == "titanic":
        run_titanic_logistic_regression(os.path.join(data_root, "titanic", "titanic_train.csv"), os.path.join(data_root, "titanic", "titanic_test.csv"), os.path.join(results_root, "titanic"), models_root)
    elif args.algo == "svm" and args.data == "titanic":
        run_titanic_svm(os.path.join(data_root, "titanic", "titanic_train.csv"), os.path.join(data_root, "titanic", "titanic_test.csv"), os.path.join(results_root, "titanic"), models_root)
    elif args.algo == "knn" and args.data == "titanic":
        run_titanic_knn(os.path.join(data_root, "titanic", "titanic_train.csv"), os.path.join(data_root, "titanic", "titanic_test.csv"), os.path.join(results_root, "titanic"), models_root)
    elif args.algo == "logistic" and args.data == "mnist":
        run_mnist_hog_logistic(os.path.join(data_root, "mnist", "mnist_01.zip"), os.path.join(results_root, "mnist"), models_root)
    elif args.algo == "knn" and args.data == "cifar10":
        run_cifar10_hog_knn(os.path.join(data_root, "cifar10_images"), os.path.join(results_root, "cifar10"), models_root)
    else:
        raise ValueError(f"Unsupported combination: algo={args.algo}, data={args.data}, process={args.process}")

if __name__ == "__main__":
    main()
