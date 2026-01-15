import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from data_loader import load_data
from preprocessing import get_preprocessor, FeatureEngineer

def train_models():
    print("Loading data...")
    train_df, test_df = load_data()
    
    # Feature Engineering (applying transformation before pipeline for custom columns)
    # Actually, let's incorporate FeatureEngineer into the pipeline if possible, 
    # BUT FeatureEngineer returns a dataframe and ColumnTransformer needs to know columns.
    # Simpler approach: Apply FeatureEngineer to the whole dataset first, then feed to pipeline.
    
    print("Applying Feature Engineering...")
    fe = FeatureEngineer()
    X = fe.transform(train_df)
    y = train_df['Survived']
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    preprocessor = get_preprocessor()
    
    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVC': SVC(probability=True, random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    
    best_name = None
    best_score = 0
    best_pipeline = None
    
    results = {}
    
    print("-" * 30)
    print("Training Models...")
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('classifier', model)])
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Evaluate
        y_pred = pipeline.predict(X_val)
        y_prob = pipeline.predict_proba(X_val)[:, 1]
        
        acc = accuracy_score(y_val, y_pred)
        auc = roc_auc_score(y_val, y_prob)
        
        results[name] = {'Accuracy': acc, 'AUC': auc}
        print(f"{name}: Accuracy={acc:.4f}, AUC={auc:.4f}")
        
        if acc > best_score:
            best_score = acc
            best_name = name
            best_pipeline = pipeline
            
    print("-" * 30)
    print(f"Best Model: {best_name} with Accuracy={best_score:.4f}")
    
    # Save best model
    joblib.dump(best_pipeline, 'best_model.pkl')
    print("Saved best model to 'best_model.pkl'")
    
    # Save feature engineer (just the class or logic isn't needed to be saved if it's stateless, 
    # but for consistent inference we need to apply it in app.py)
    # We will import it in app.py.

if __name__ == "__main__":
    train_models()
