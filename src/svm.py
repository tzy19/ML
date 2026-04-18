import os
import joblib
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from src.data_preprocess import load_titanic_train_test, clean_titanic_data

def preprocess_titanic_svm(train_df, test_df=None, label_col="2urvived"):
    train_df = train_df.copy()
    zero_like_cols = [col for col in train_df.columns if col.startswith("zero")]
    drop_cols = ["Passengerid"]
    train_df = train_df.drop(columns=drop_cols + zero_like_cols, errors="ignore")
    train_df = clean_titanic_data(train_df)
    if test_df is not None:
        test_df = test_df.copy().drop(columns=drop_cols + zero_like_cols, errors="ignore")
        test_df = clean_titanic_data(test_df)
    feature_cols = [c for c in train_df.columns if c != label_col]
    X_train = train_df[feature_cols]; y_train = train_df[label_col].astype(int).values
    if test_df is not None:
        X_test = test_df[feature_cols]; y_test = test_df[label_col].astype(int).values
        return X_train, y_train, X_test, y_test, feature_cols
    return X_train, y_train, feature_cols

def build_svm_model():
    return Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42))])

def run_titanic_svm(train_path, test_path, results_dir, models_dir):
    os.makedirs(results_dir, exist_ok=True); os.makedirs(models_dir, exist_ok=True)
    train_df, test_df = load_titanic_train_test(train_path, test_path)
    X_train, y_train, X_test, y_test, feature_cols = preprocess_titanic_svm(train_df, test_df)
    model = build_svm_model(); model.fit(X_train, y_train)
    train_pred = model.predict(X_train); test_pred = model.predict(X_test)
    train_acc = accuracy_score(y_train, train_pred); test_acc = accuracy_score(y_test, test_pred)
    with open(os.path.join(results_dir, "svm_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"Train Accuracy: {train_acc:.6f}\nTest Accuracy: {test_acc:.6f}\n\nTest Confusion Matrix:\n{confusion_matrix(y_test, test_pred)}\n\nTest Classification Report:\n{classification_report(y_test, test_pred, digits=4)}")
    joblib.dump({"model": model, "feature_cols": feature_cols}, os.path.join(models_dir, "svm_titanic_model.joblib"))
