import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve
import shap
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Stanley Final Company - Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and return the customer churn dataset"""
    df = pd.read_csv('customer_churn_prediction_dataset.csv')
    return df

@st.cache_resource
def prepare_data(df):
    """Prepare data for model training"""
    # Create a copy
    data = df.copy()
    
    # Data cleaning
    data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
    data['TotalCharges'].fillna(data['MonthlyCharges'], inplace=True)
    
    # Separate features and target
    X = data.drop('Churn', axis=1)
    y = data['Churn'].map({'Yes': 1, 'No': 0})
    
    # Encode categorical variables
    label_encoders = {}
    categorical_cols = X.select_dtypes(include=['object']).columns
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
    
    return X, y, label_encoders, data

@st.cache_resource
def train_model(X, y):
    """Train Random Forest model"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    return model, X_train, X_test, y_train, y_test

def main():
    # Title
    st.markdown("""
        <h1 style='text-align: center; color: #1f77b4;'>
            🏢 Stanley Final Company Ltd
        </h1>
        <h2 style='text-align: center; color: #666;'>
            Customer Churn Prediction System
        </h2>
        <hr style='margin: 2rem 0;'>
    """, unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    X, y, label_encoders, original_data = prepare_data(df)
    model, X_train, X_test, y_train, y_test = train_model(X, y)
    
    # Sidebar navigation
    st.sidebar.title("📋 Navigation")
    page = st.sidebar.radio(
        "Select Page:",
        ["Dashboard", "Model Performance", "SHAP Explainability", "Predictions", "Data Overview"]
    )
    
    if page == "Dashboard":
        show_dashboard(df, model, X_test, y_test, X, y)
    elif page == "Model Performance":
        show_model_performance(model, X_test, y_test, X_train, y_train)
    elif page == "SHAP Explainability":
        show_shap_analysis(model, X, X_test)
    elif page == "Predictions":
        show_prediction_interface(model, X, label_encoders, original_data)
    elif page == "Data Overview":
        show_data_overview(original_data)

def show_dashboard(df, model, X_test, y_test, X, y):
    """Display main dashboard"""
    st.header("📊 Dashboard Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_customers = len(df)
        st.metric("Total Customers", f"{total_customers:,}", "")
    
    with col2:
        churned = (df['Churn'] == 'Yes').sum()
        st.metric("Churned Customers", f"{churned:,}", "")
    
    with col3:
        churn_rate = (churned / total_customers) * 100
        st.metric("Churn Rate", f"{churn_rate:.2f}%", "")
    
    with col4:
        accuracy = model.score(X_test, y_test)
        st.metric("Model Accuracy", f"{accuracy:.2f}%", "")
    
    st.divider()
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Churn Distribution - Pie Chart")
        churn_counts = df['Churn'].value_counts()
        
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = ['#ff6b6b', '#51cf66']
        wedges, texts, autotexts = ax.pie(
            churn_counts.values,
            labels=['Churned', 'Retained'] if churn_counts.index[0] == 'Yes' else ['Retained', 'Churned'],
            autopct='%1.1f%%',
            startangle=90,
            colors=colors,
            textprops={'fontsize': 12, 'weight': 'bold'}
        )
        ax.set_title('Customer Churn Distribution', fontsize=14, weight='bold', pad=20)
        st.pyplot(fig, use_container_width=True)
    
    with col2:
        st.subheader("Prediction Distribution - Pie Chart")
        predictions = model.predict(X)
        pred_counts = pd.Series(predictions).value_counts()
        
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = ['#ff6b6b', '#51cf66']
        wedges, texts, autotexts = ax.pie(
            pred_counts.values,
            labels=['Churned', 'Retained'] if pred_counts.index[0] == 1 else ['Retained', 'Churned'],
            autopct='%1.1f%%',
            startangle=90,
            colors=colors,
            textprops={'fontsize': 12, 'weight': 'bold'}
        )
        ax.set_title('Model Predictions Distribution', fontsize=14, weight='bold', pad=20)
        st.pyplot(fig, use_container_width=True)
    
    st.divider()
    
    # Feature importance
    st.subheader("🎯 Top 10 Feature Importance")
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False).head(10)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(feature_importance)), feature_importance['Importance'].values, color='#1f77b4')
    ax.set_yticks(range(len(feature_importance)))
    ax.set_yticklabels(feature_importance['Feature'].values)
    ax.set_xlabel('Importance Score', fontsize=11, weight='bold')
    ax.set_title('Top 10 Feature Importance in Churn Prediction', fontsize=12, weight='bold')
    ax.invert_yaxis()
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

def show_model_performance(model, X_test, y_test, X_train, y_train):
    """Display model performance metrics"""
    st.header("📈 Model Performance Analysis")
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        train_accuracy = model.score(X_train, y_train)
        st.metric("Training Accuracy", f"{train_accuracy:.4f}", "")
    
    with col2:
        test_accuracy = model.score(X_test, y_test)
        st.metric("Testing Accuracy", f"{test_accuracy:.4f}", "")
    
    with col3:
        auc_score = roc_auc_score(y_test, y_pred_proba)
        st.metric("ROC-AUC Score", f"{auc_score:.4f}", "")
    
    st.divider()
    
    # Classification Report
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Classification Report")
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df.round(4), use_container_width=True)
    
    with col2:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True, ax=ax,
                   xticklabels=['No Churn', 'Churn'],
                   yticklabels=['No Churn', 'Churn'])
        ax.set_ylabel('True Label', fontsize=11, weight='bold')
        ax.set_xlabel('Predicted Label', fontsize=11, weight='bold')
        ax.set_title('Confusion Matrix', fontsize=12, weight='bold')
        st.pyplot(fig, use_container_width=True)
    
    st.divider()
    
    # ROC Curve
    st.subheader("ROC Curve")
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(fpr, tpr, color='#1f77b4', lw=2, label=f'ROC Curve (AUC = {auc_score:.4f})')
    ax.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--', label='Random Classifier')
    ax.set_xlabel('False Positive Rate', fontsize=11, weight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=11, weight='bold')
    ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=12, weight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    st.pyplot(fig, use_container_width=True)

def show_shap_analysis(model, X, X_test):
    """Display SHAP explainability analysis"""
    st.header("🔍 SHAP Explainability Analysis")
    
    st.info("SHAP (SHapley Additive exPlanations) values explain the output of the Random Forest model for each prediction.")
    
    # Create SHAP explainer
    with st.spinner("Calculating SHAP values... This may take a moment."):
        try:
            # Use a sample for SHAP calculations
            sample_size = min(len(X_test), 50)
            X_sample = X_test.iloc[:sample_size].copy()
            
            explainer = shap.TreeExplainer(model)
            shap_values_raw = explainer.shap_values(X_sample)
            
            # Handle list output (for binary classification)
            if isinstance(shap_values_raw, list):
                shap_values = shap_values_raw[1]
            else:
                shap_values = shap_values_raw
            
        except Exception as e:
            st.error(f"Error calculating SHAP values: {str(e)}")
            return
    
    st.divider()
    
    # Summary plot (mean absolute SHAP values)
    st.subheader("Feature Impact Summary (SHAP)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        try:
            fig, ax = plt.subplots(figsize=(10, 8))
            shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        except Exception as e:
            st.warning(f"Could not generate summary plot: {str(e)}")
    
    with col2:
        st.write("""
        **Interpretation:**
        - Shows the average magnitude of SHAP values for each feature
        - Taller bars indicate features with more impact on predictions
        - Helps identify the most influential variables in churn predictions
        """)
    
    st.divider()
    
    # Feature importance from SHAP
    st.subheader("Mean Absolute SHAP Values by Feature")
    
    try:
        # Calculate mean absolute SHAP values
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        shap_importance_df = pd.DataFrame({
            'Feature': X_sample.columns,
            'Mean |SHAP|': mean_abs_shap
        }).sort_values('Mean |SHAP|', ascending=False)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(range(len(shap_importance_df)), shap_importance_df['Mean |SHAP|'].values, color='#1f77b4')
        ax.set_yticks(range(len(shap_importance_df)))
        ax.set_yticklabels(shap_importance_df['Feature'].values)
        ax.set_xlabel('Mean |SHAP Value|', fontsize=11, weight='bold')
        ax.set_title('Feature Importance (SHAP Analysis)', fontsize=12, weight='bold')
        ax.invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    except Exception as e:
        st.warning(f"Could not generate importance chart: {str(e)}")
    
    st.divider()
    
    # Interactive feature analysis
    st.subheader("Feature Analysis")
    
    feature_cols = X_sample.columns.tolist()
    selected_feature = st.selectbox("Select a feature to analyze:", feature_cols)
    
    try:
        feature_idx = X_sample.columns.get_loc(selected_feature)
        
        # Create a simple scatter plot
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x_vals = X_sample.iloc[:, feature_idx].values
        y_vals = shap_values[:, feature_idx]
        
        # Create scatter plot
        scatter = ax.scatter(x_vals, y_vals, alpha=0.6, s=100, c=y_vals, cmap='RdYlGn', edgecolors='black', linewidth=0.5)
        ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
        ax.set_xlabel(f'{selected_feature} Value', fontsize=11, weight='bold')
        ax.set_ylabel('SHAP Value (Impact on Prediction)', fontsize=11, weight='bold')
        ax.set_title(f'SHAP Analysis: {selected_feature}', fontsize=12, weight='bold')
        ax.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('SHAP Value', fontsize=10)
        
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        
        # Show statistics
        st.write(f"""
        **Statistics for {selected_feature}:**
        - Mean SHAP Value: {y_vals.mean():.4f}
        - Max SHAP Value: {y_vals.max():.4f}
        - Min SHAP Value: {y_vals.min():.4f}
        - Feature Range: {x_vals.min():.4f} to {x_vals.max():.4f}
        """)
        
    except Exception as e:
        st.warning(f"Could not generate feature analysis: {str(e)}")
    
    st.write("""
    **How to interpret:**
    - **Positive SHAP values** (green): Push prediction toward churn risk
    - **Negative SHAP values** (red): Push prediction toward retention
    - **Higher absolute values**: Stronger impact on prediction
    """)

def show_prediction_interface(model, X, label_encoders, original_data):
    """Display prediction interface"""
    st.header("🔮 Make Predictions")
    
    st.write("Enter customer information to predict churn probability:")
    
    # Create input form
    input_data = {}
    
    categorical_features = original_data.select_dtypes(include=['object']).columns.tolist()
    if 'customerID' in categorical_features:
        categorical_features.remove('customerID')
    if 'Churn' in categorical_features:
        categorical_features.remove('Churn')
    
    numeric_features = original_data.select_dtypes(include=['int64', 'float64']).columns.tolist()
    if 'customerID' in numeric_features:
        numeric_features.remove('customerID')
    
    # Create columns for inputs
    col1, col2, col3 = st.columns(3)
    
    col_idx = 0
    cols = [col1, col2, col3]
    
    # Categorical inputs
    for feature in categorical_features:
        unique_values = original_data[feature].unique().tolist()
        if len(unique_values) > 0:
            col = cols[col_idx % 3]
            with col:
                input_data[feature] = st.selectbox(feature, unique_values)
            col_idx += 1
    
    # Numeric inputs
    for feature in numeric_features:
        col = cols[col_idx % 3]
        with col:
            min_val = original_data[feature].min()
            max_val = original_data[feature].max()
            input_data[feature] = st.slider(
                feature,
                min_value=float(min_val),
                max_value=float(max_val),
                value=float(original_data[feature].median())
            )
        col_idx += 1
    
    if st.button("🎯 Predict Churn", type="primary", use_container_width=True):
        # Prepare input for prediction
        input_df = pd.DataFrame([input_data])
        
        # Encode categorical features
        for col in categorical_features:
            if col in label_encoders:
                input_df[col] = label_encoders[col].transform(input_df[col])
        
        # Ensure all features are present
        for col in X.columns:
            if col not in input_df.columns:
                input_df[col] = 0
        
        input_df = input_df[X.columns]
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]
        
        st.divider()
        st.subheader("Prediction Result")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.error("⚠️ High Risk of Churn", icon="🚨")
                churn_prob = probability[1]
                st.metric("Churn Probability", f"{churn_prob*100:.2f}%", "High Risk")
            else:
                st.success("✅ Low Risk of Churn", icon="✅")
                churn_prob = probability[1]
                st.metric("Churn Probability", f"{churn_prob*100:.2f}%", "Low Risk")
        
        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            labels = ['No Churn', 'Churn']
            colors = ['#51cf66', '#ff6b6b']
            ax.pie(probability, labels=labels, autopct='%1.1f%%', startangle=90,
                  colors=colors, textprops={'fontsize': 12, 'weight': 'bold'})
            ax.set_title('Prediction Probability Distribution', fontsize=12, weight='bold')
            st.pyplot(fig, use_container_width=True)

def show_data_overview(data):
    """Display data overview"""
    st.header("📋 Data Overview")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Records", len(data))
    with col2:
        st.metric("Total Features", len(data.columns))
    with col3:
        st.metric("Missing Values", data.isnull().sum().sum())
    
    st.divider()
    
    # Dataset preview
    st.subheader("Dataset Preview")
    st.dataframe(data.head(10), use_container_width=True)
    
    st.divider()
    
    # Data statistics
    st.subheader("Data Statistics")
    st.dataframe(data.describe(), use_container_width=True)
    
    st.divider()
    
    # Data types
    st.subheader("Data Types")
    st.dataframe(data.dtypes, use_container_width=True)

if __name__ == "__main__":
    main()
