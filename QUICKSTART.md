# Quick Start Guide - Stanley Final Company Customer Churn Prediction

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies
Open PowerShell/Command Prompt in the project directory and run:
```bash
pip install -r requirements.txt
```

### Step 2: Run the Application
```bash
streamlit run customerchurn.py
```

### Step 3: Open in Browser
The app will automatically open at `http://localhost:8501`

---

## 📊 What You'll See

### Dashboard
- **Pie Charts**: Actual vs predicted churn distribution
- **Key Metrics**: Total customers, churn rate, model accuracy
- **Feature Importance**: Top 10 factors influencing churn

### Model Performance
- **Accuracy Metrics**: Training and test performance
- **ROC Curve**: Model's discriminative ability
- **Confusion Matrix**: Prediction breakdown

### SHAP Explainability
- **Feature Impact**: Which factors matter most
- **Dependence Plots**: Feature-prediction relationships
- **Interactive Analysis**: Explore individual features

### Predictions
- **Input Form**: Enter customer details
- **Churn Risk**: Get churn probability instantly
- **Visual Output**: Probability pie chart

### Data Overview
- **Dataset Preview**: First 10 rows
- **Statistics**: Summary of all columns
- **Data Quality**: Check for missing values

---

## 🎯 Key Features

✅ **Random Forest Model** - 100 decision trees for robust predictions
✅ **SHAP Analysis** - Transparent, explainable predictions
✅ **Real-time Predictions** - Instant churn risk assessment
✅ **Comprehensive Visualizations** - Pie charts, bar plots, ROC curves
✅ **Interactive Interface** - Sidebar navigation and input forms
✅ **Performance Metrics** - Accuracy, AUC-ROC, classification reports

---

## 📈 Using the Dashboard

1. **Check Overall Health**
   - View total customers and churn rate
   - Compare model accuracy

2. **Analyze Features**
   - See which factors drive churn most
   - Use insights for business decisions

3. **Monitor Predictions**
   - Compare actual vs predicted distributions
   - Identify prediction patterns

---

## 🔮 Making Predictions

1. Go to **Predictions** tab
2. Enter customer information:
   - Select categorical options
   - Adjust numeric sliders
3. Click **Predict Churn**
4. View results:
   - Churn probability percentage
   - Risk level (High/Low)
   - Visual probability distribution

---

## 🔍 Understanding SHAP

**SHAP (SHapley Additive exPlanations)**:
- Explains why the model makes specific predictions
- Shows feature contributions (positive = increases churn risk)
- Interactive feature dependency analysis

### How to Read SHAP Plots:
- **Longer bars** = more important features
- **Positive SHAP values** = pushes prediction toward churn
- **Negative SHAP values** = pushes prediction toward retention

---

## ⚙️ System Requirements

- **Python**: 3.8+
- **RAM**: 4GB minimum (8GB recommended)
- **Storage**: 500MB for dependencies

---

## 🆘 Troubleshooting

### App won't start?
```bash
# Check Python version
python --version

# Clear cache and restart
streamlit cache clear
streamlit run customerchurn.py
```

### Slow performance?
- Close other applications
- The SHAP tab may take 30-60 seconds for first calculation
- This is normal - SHAP computes shapley values for each sample

### Missing modules?
```bash
pip install --upgrade -r requirements.txt
```

---

## 💡 Tips for Best Results

1. **First Load**: Initial SHAP calculation takes time - be patient
2. **Feature Analysis**: Use top features for targeted retention strategies
3. **Risk Segmentation**: Use churn probabilities to prioritize customers
4. **Regular Updates**: Retrain model with new data monthly for accuracy

---

## 📝 Dataset Structure

The CSV file should contain:
- **Customer Info**: ID, demographics, service details
- **Services**: Phone, internet, security, backup, etc.
- **Contract**: Type, paperless billing, payment method
- **Charges**: Monthly and total charges
- **Target**: Churn (Yes/No)

---

## 🎨 Customization

Edit `customerchurn.py` to:
- Change model parameters
- Modify colors and styling
- Add new analysis features
- Adjust sidebar options

---

## 📞 Support

For issues or questions:
1. Check README.md for detailed documentation
2. Review inline code comments
3. Verify dataset format matches requirements

---

**Ready to predict customer churn? Run `streamlit run customerchurn.py` now! 🚀**
