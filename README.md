# Titanic Survival Prediction

This project uses machine learning to predict the survival of Titanic passengers.

## Features
- **Data Preprocessing**: Imputation, Categorical Encoding, Scaling.
- **Feature Engineering**: Title extraction, Family Size, IsAlone.
- **Model Training**: Compares Logistic Regression, Random Forest, SVM, and XGBoost.
- **Deep Learning**: (Not included, focusing on interpretability).
- **Web App**: Streamlit-based interface for real-time predictions.
- **Interpretability**: SHAP values for model explanation.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

1. **Load Data**:
   The `data_loader.py` script automatically downloads `train.csv` and `test.csv`.

2. **EDA**:
   ```bash
   python perform_eda.py
   ```
   Outputs are saved in `eda_outputs/`.

3. **Train Model**:
   ```bash
   python train_model.py
   ```
   This saves `best_model.pkl`.

4. **Run App**:
   ```bash
   streamlit run app.py
   ```

## File Structure
- `data_loader.py`: Downloads dataset.
- `preprocessing.py`: Feature engineering and cleaning logic.
- `perform_eda.py`: Generates EDA plots.
- `train_model.py`: Trains and saves the best model.
- `app.py`: Streamlit application.
