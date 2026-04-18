import io
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import MinMaxScaler, StandardScaler

def load_house_data(path: str):
    df = pd.read_csv(path)
    X = df[["x1", "x2", "x3", "x4"]].values
    y = df["y"].values
    return X, y

def zscore_normalize(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return (X - mean) / std

def add_bias(X: np.ndarray) -> np.ndarray:
    ones = np.ones((X.shape[0], 1))
    return np.hstack([ones, X])

def load_titanic_train_test(train_path: str, test_path: str):
    return pd.read_csv(train_path), pd.read_csv(test_path)

def drop_zero_columns_by_train(train_df: pd.DataFrame, test_df: pd.DataFrame):
    zero_cols = [col for col in train_df.columns if (train_df[col] == 0).all()]
    return train_df.drop(columns=zero_cols), test_df.drop(columns=zero_cols, errors="ignore"), zero_cols

def clean_titanic_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in [c for c in ["Age", "Fare", "sibsp", "Parch"] if c in df.columns]:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mean())
    for col in [c for c in ["Sex", "Pclass", "Embarked"] if c in df.columns]:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])
    if "Fare" in df.columns:
        fare_mean = df["Fare"].mean()
        fare_threshold = fare_mean * 10
        df.loc[df["Fare"] > fare_threshold, "Fare"] = fare_mean
    return df

def encode_titanic_onehot(train_df: pd.DataFrame, test_df: pd.DataFrame):
    train_df = pd.get_dummies(train_df, columns=["Sex", "Pclass", "Embarked"], drop_first=True)
    test_df = pd.get_dummies(test_df, columns=["Sex", "Pclass", "Embarked"], drop_first=True)
    all_cols = sorted(set(train_df.columns) | set(test_df.columns))
    return train_df.reindex(columns=all_cols, fill_value=0), test_df.reindex(columns=all_cols, fill_value=0)

def prepare_titanic_xy(train_df: pd.DataFrame, test_df: pd.DataFrame, label_col: str = "2urvived"):
    train_df, test_df, _ = drop_zero_columns_by_train(train_df, test_df)
    train_df = clean_titanic_data(train_df)
    test_df = clean_titanic_data(test_df)
    train_df, test_df = encode_titanic_onehot(train_df, test_df)
    if "Passengerid" in train_df.columns:
        train_df = train_df.drop(columns=["Passengerid"])
    if "Passengerid" in test_df.columns:
        test_df = test_df.drop(columns=["Passengerid"])
    feature_cols = [c for c in train_df.columns if c != label_col]
    return train_df[feature_cols].values, train_df[label_col].values.astype(int), test_df[feature_cols].values, test_df[label_col].values.astype(int), feature_cols

def minmax_scale_train_test(X_train: np.ndarray, X_test: np.ndarray):
    scaler = MinMaxScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), scaler

def standard_scale_train_test(X_train: np.ndarray, X_test: np.ndarray):
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), scaler

def prepare_titanic_numeric(train_path: str, test_path: str, label_col: str = "2urvived"):
    train = pd.read_csv(train_path).copy()
    test = pd.read_csv(test_path).copy()
    age_median = train["Age"].median()
    fare_median = train["Fare"].median()
    embarked_mode = train["Embarked"].mode(dropna=True)[0]
    for df in (train, test):
        df["Age"] = df["Age"].fillna(age_median)
        df["Fare"] = df["Fare"].fillna(fare_median)
        df["Embarked"] = df["Embarked"].fillna(embarked_mode)
    constant_cols = [c for c in train.columns if c != label_col and train[c].nunique(dropna=False) <= 1]
    feature_cols = [c for c in train.columns if c not in constant_cols + [label_col, "Passengerid"]]
    X_train = train[feature_cols].to_numpy(dtype=float)
    y_train = train[label_col].to_numpy(dtype=int)
    X_test = test[feature_cols].to_numpy(dtype=float)
    y_test = test[label_col].to_numpy(dtype=int)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std
    kd_cols = ["Age", "Fare"]
    X_train_kd = train[kd_cols].to_numpy(dtype=float)
    X_test_kd = test[kd_cols].to_numpy(dtype=float)
    kd_mean = X_train_kd.mean(axis=0)
    kd_std = X_train_kd.std(axis=0)
    kd_std[kd_std == 0] = 1.0
    X_train_kd_scaled = (X_train_kd - kd_mean) / kd_std
    X_test_kd_scaled = (X_test_kd - kd_mean) / kd_std
    return {"train_df": train, "test_df": test, "feature_cols": feature_cols, "constant_cols": constant_cols, "X_train_scaled": X_train_scaled, "X_test_scaled": X_test_scaled, "y_train": y_train, "y_test": y_test, "X_train_kd_scaled": X_train_kd_scaled, "X_test_kd_scaled": X_test_kd_scaled}

def load_mnist_01_from_zip(zip_path: str):
    X_images, y = [], []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if n.endswith(".png") and ("/0/" in n or "/1/" in n)]
        names.sort()
        for name in names:
            label = 0 if "/0/" in name else 1
            img = Image.open(io.BytesIO(zf.read(name))).convert("L")
            arr = np.array(img, dtype=np.float32) / 255.0
            X_images.append(arr)
            y.append(label)
    return np.array(X_images, dtype=np.float32), np.array(y, dtype=np.int32)
