import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
from data_loader import load_data
from preprocessing import clean_data

def perform_eda():
    if not os.path.exists('eda_outputs'):
        os.makedirs('eda_outputs')
        
    print("Loading data...")
    train_df, _ = load_data()
    
    print("-" * 30)
    print("Initial Data Info:")
    print(train_df.info())
    print("-" * 30)
    print("Missing Values:")
    print(train_df.isnull().sum())
    
    # Visualizations
    # 1. Survival Rate
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Survived', data=train_df)
    plt.title('Survival Count')
    plt.savefig('eda_outputs/survival_count.png')
    plt.close()
    
    # 2. Survival by Sex
    plt.figure(figsize=(6, 4))
    sns.barplot(x='Sex', y='Survived', data=train_df)
    plt.title('Survival Rate by Sex')
    plt.savefig('eda_outputs/survival_by_sex.png')
    plt.close()
    
    # 3. Survival by Pclass
    plt.figure(figsize=(6, 4))
    sns.barplot(x='Pclass', y='Survived', data=train_df)
    plt.title('Survival Rate by Pclass')
    plt.savefig('eda_outputs/survival_by_pclass.png')
    plt.close()
    
    # 4. Correlation Heatmap (Numerical)
    plt.figure(figsize=(10, 8))
    numeric_df = train_df.select_dtypes(include=['number'])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.savefig('eda_outputs/correlation_heatmap_raw.png')
    plt.close()
    
    # Analyze Feature Engineered Data
    print("-" * 30)
    print("Analyzing Feature Engineered Data...")
    df_clean = clean_data(train_df)
    
    print(df_clean.head())
    
    # Correlation after engineering
    plt.figure(figsize=(12, 10))
    numeric_clean = df_clean.select_dtypes(include=['number'])
    sns.heatmap(numeric_clean.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap (Engineered)')
    plt.savefig('eda_outputs/correlation_heatmap_engineered.png')
    plt.close()
    
    print("EDA Completed. Check eda_outputs folder.")

if __name__ == "__main__":
    perform_eda()
