import os

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.datasets import load_breast_cancer

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

HEART_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
             "heart-disease/processed.cleveland.data")
GERMAN_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
              "statlog/german/german.data")


def _ensure_cached(url, filename):
    """Download from UCI on first run, read from data/ on every subsequent run."""
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        import urllib.request
        print(f"  Downloading {filename} from UCI...")
        urllib.request.urlretrieve(url, path)
    return path


def load_heart():
    path = _ensure_cached(HEART_URL, 'heart.csv')
    cols = ['age','sex','cp','trestbps','chol','fbs','restecg',
            'thalach','exang','oldpeak','slope','ca','thal','target']
    df = pd.read_csv(path, names=cols, na_values='?')

    df = df.dropna()
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna()
    df['target'] = (df['target'] > 0).astype(int)
    features = [c for c in df.columns if c != 'target']
    print(f"  Heart Disease: {df.shape[0]} samples, {len(features)} features, prevalence={df['target'].mean():.2f}")
    return df, features, 'target'


def load_german():
    path = _ensure_cached(GERMAN_URL, 'german.data')
    cols = ['status','duration','history','purpose','amount','savings',
            'employment','installment_rate','personal','other_debtors',
            'residence','property','age','other_plans','housing',
            'existing_credits','job','dependents','telephone',
            'foreign_worker','target']
    df = pd.read_csv(path, sep=' ', names=cols)

    t = df['target'].values
    if hasattr(t[0], 'lower'):
        df['target'] = df['target'].apply(lambda x: 1 if str(x).lower()=='bad' else 0)
    else:
        t = t.astype(int)
        if set(t) <= {1,2}:
            df['target'] = (t == 2).astype(int)

    for c in df.select_dtypes(include='object').columns:
        if c != 'target':
            df[c] = LabelEncoder().fit_transform(df[c].astype(str))

    feature_cols = [c for c in df.columns if c != 'target']
    df = df.dropna()
    print(f"  German Credit: {df.shape[0]} samples, {len(feature_cols)} features, default rate={df['target'].mean():.2f}")
    return df, feature_cols, 'target'


def load_breast():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = 1 - data.target
    features = list(data.feature_names)
    print(f"  Breast Cancer: {df.shape[0]} samples, {len(features)} features, malignant rate={df['target'].mean():.2f}")
    return df, features, 'target'


def refresh_data():
    """Force re-download of datasets from UCI."""
    for filename in ['heart.csv', 'german.data']:
        path = os.path.join(DATA_DIR, filename)
        if os.path.exists(path):
            os.remove(path)
    _ensure_cached(HEART_URL, 'heart.csv')
    _ensure_cached(GERMAN_URL, 'german.data')
    print("  Done.")
