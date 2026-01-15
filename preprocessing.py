import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        # Extract Title from Name
        X['Title'] = X['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
        # Simplify titles
        X['Title'] = X['Title'].replace(['Lady', 'Countess','Capt', 'Col',\
            'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
        X['Title'] = X['Title'].replace('Mlle', 'Miss')
        X['Title'] = X['Title'].replace('Ms', 'Miss')
        X['Title'] = X['Title'].replace('Mme', 'Mrs')
        
        # Family Size
        X['FamilySize'] = X['SibSp'] + X['Parch'] + 1
        X['IsAlone'] = 1
        X.loc[X['FamilySize'] > 1, 'IsAlone'] = 0
        
        # Cabin - Extract Deck? Too many missing values, maybe just Drop or use HasCabin
        X['HasCabin'] = X['Cabin'].apply(lambda x: 0 if pd.isna(x) else 1)
        
        # Drop irrelevant columns
        # PassengerId is needed for submission but not for training, can be dropped or kept as index
        # Name is now redundant
        # Ticket is high cardinality, dropping for simplicity
        # Cabin dropped (using HasCabin)
        drop_cols = ['Name', 'Ticket', 'Cabin', 'PassengerId']
        # Check if they exist before dropping
        drop_cols = [c for c in drop_cols if c in X.columns]
        X = X.drop(drop_cols, axis=1)
        
        return X

def get_preprocessor():
    # Numeric features
    # 'Age', 'Fare', 'FamilySize'
    # Note: FamilySize is created in FeatureEngineer, so we need to valid columns AFTER FeatureEngineer
    # This is tricky with ColumnTransformer if columns don't exist yet.
    # So we should probably apply FeatureEngineer first, THEN ColumnTransformer.
    
    # Let's map out the flow:
    # 1. FeatureEngineer (adds Title, FamilySize, HasCabin; drops Name, Ticket, Cabin, PassengerId)
    # 2. Imputation & Scaling/Encoding
    
    # Columns after FeatureEngineer:
    # Pclass, Sex, Age, SibSp, Parch, Fare, Embarked, Title, FamilySize, IsAlone, HasCabin
    
    numeric_features = ['Age', 'Fare', 'FamilySize', 'SibSp', 'Parch']
    categorical_features = ['Pclass', 'Sex', 'Embarked', 'Title', 'IsAlone', 'HasCabin']
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    return preprocessor

def clean_data(df):
    # A standalone function if we want to debug easily without pipeline
    fe = FeatureEngineer()
    df_eng = fe.transform(df)
    return df_eng
