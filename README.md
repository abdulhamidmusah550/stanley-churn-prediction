# Stanley Final Company Ltd - Customer Churn Prediction System

## Overview
A comprehensive Streamlit application for predicting customer churn using Random Forest machine learning algorithm with SHAP explainability and advanced visualizations.

## Features

### 🎯 Core Components
1. **Dashboard** - Overview of key metrics and churn distribution
   - Total customers, churn rate, and model accuracy
   - Churn distribution pie chart
   - Model prediction distribution pie chart
   - Top 10 feature importance analysis

2. **Model Performance** - Detailed performance metrics
   - Training and testing accuracy
   - ROC-AUC score
   - Classification report
   - Confusion matrix
   - ROC curve visualization

3. **SHAP Explainability** - Model interpretability
   - Feature impact summary
   - SHAP dependence plots
   - Individual feature contribution analysis
   - Interactive feature selection

4. **Predictions** - Real-time churn prediction
   - Input customer information
   - Get immediate churn probability
   - Visual probability distribution
   - Risk assessment

5. **Data Overview** - Dataset exploration
   - Data preview and statistics
   - Data types and missing values
   - Comprehensive data summary

## Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Setup Steps

1. **Install Required Packages**
```bash
pip install -r requirements.txt
```

2. **Run the Application**
```bash
streamlit run customerchurn.py
```

3. **Access the Application**
Open your browser and navigate to:
```
http://localhost:8501
```

## Required Files
- `customerchurn.py` - Main Streamlit application
- `customer_churn_prediction_dataset.csv` - Customer data with churn labels
- `requirements.txt` - Python dependencies

## Machine Learning Model Details

### Algorithm: Random Forest Classifier
- **Number of Estimators**: 100 trees
- **Max Depth**: 15
- **Min Samples Split**: 5
- **Min Samples Leaf**: 2
- **Random State**: 42 (for reproducibility)

### Data Processing
- Automatic encoding of categorical variables
- Numeric feature normalization
- Missing value handling
- Train-test split: 80-20

## Key Metrics Explained

### Accuracy
Percentage of correct predictions out of total predictions.

### ROC-AUC Score
Measures the model's ability to distinguish between churned and retained customers (0.5 = random, 1.0 = perfect).

### Feature Importance
Shows which customer attributes have the most influence on churn predictions.

### SHAP Values
Explain the contribution of each feature to individual predictions, providing model transparency.

## Usage Guide

### 1. Dashboard Tab
- View overall churn statistics
- See model's prediction accuracy
- Analyze top influential features
- Compare actual vs predicted distributions

### 2. Model Performance Tab
- Evaluate model accuracy on training and test data
- Review detailed classification metrics
- Analyze confusion matrix
- Examine ROC curve

### 3. SHAP Explainability Tab
- Understand feature impacts on predictions
- Explore individual feature dependencies
- Analyze feature-prediction relationships
- Get insights into model decision-making

### 4. Predictions Tab
- Input new customer data
- Select from categorical options or adjust numeric values
- Get immediate churn risk assessment
- View probability distribution

### 5. Data Overview Tab
- Review raw dataset
- Check data statistics
- Confirm data types
- Identify data quality issues

## Interpreting SHAP Plots

### Summary Plot (Bar)
- Shows average absolute SHAP values
- Longer bars = more important features
- Identifies top drivers of churn

### Dependence Plots
- X-axis: Feature value
- Y-axis: SHAP value (impact on prediction)
- Shows non-linear relationships
- Color indicates potential interactions

## Customer Features Analyzed

### Demographic
- Gender
- Senior Citizen Status
- Partner Status
- Dependents

### Service Information
- Tenure
- Phone Service
- Multiple Lines
- Internet Service Type
- Online Security
- Online Backup
- Device Protection
- Tech Support
- Streaming TV
- Streaming Movies

### Contract & Billing
- Contract Type
- Paperless Billing
- Payment Method

### Financial
- Monthly Charges
- Total Charges

## Model Performance Tips

1. **Feature Importance**: Focus retention efforts on top churn-driving features
2. **Risk Segmentation**: Use predicted churn probabilities to segment customers
3. **SHAP Analysis**: Understand why specific customers are at risk
4. **Continuous Improvement**: Retrain model as new data becomes available

## Troubleshooting

### App won't start
```bash
streamlit run customerchurn.py --logger.level=debug
```

### Missing dependencies
```bash
pip install --upgrade -r requirements.txt
```

### Slow SHAP calculations
SHAP calculations can be computationally intensive. For large datasets, consider using a sample.

## Performance Optimization

- Model training uses multi-core processing (`n_jobs=-1`)
- Data caching with `@st.cache_data` for faster loads
- Model caching with `@st.cache_resource` to avoid retraining

## Company Information
**Stanley Final Company Ltd** - Customer Churn Prediction System
Built with Streamlit, Scikit-learn, and SHAP

## Support & Customization

For customization or additional features, you can modify:
- Model parameters in `train_model()` function
- Feature engineering in `prepare_data()` function
- Visualization styles in individual display functions
- Navigation options in sidebar

## Version History
- v1.0: Initial release with Random Forest model, SHAP analysis, and comprehensive visualizations

---
*Last Updated: May 2026*
