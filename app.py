from flask import Flask, request, render_template, redirect, url_for, session
import math
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score, KFold
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.decomposition import PCA
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import RandomOverSampler
from lime.lime_tabular import LimeTabularExplainer
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix, roc_curve, mean_absolute_error, mean_squared_error
import webview

# Set the matplotlib backend to 'Agg' for non-interactive plotting
plt.switch_backend('Agg')

app = Flask(__name__)
# window = webview.create_window("FFH Prediction", app, width=800, height=600)
app.config['UPLOAD_FOLDER'] = 'uploads/'
app.config['STATIC_FOLDER'] = 'static/'
app.secret_key = 'supersecretkey'

# Ensure the upload and static folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['STATIC_FOLDER'], exist_ok=True)

# Preprocessing function for the hard-coded training dataset
def preprocess_training_data():
    training_data = pd.read_csv('./uploads/training_sample_2.csv')
    training_data.columns = training_data.columns.str.strip()
    
    X_train = training_data.drop(columns=['Incident Date', 'Fall'])
    y_train = training_data["Fall"].map({'No': 0, 'Yes': 1})

    # Handle categorical features in the training dataset
    categorical_columns = X_train.select_dtypes(include=['object']).columns
    X_train_encoded = pd.get_dummies(X_train, columns=categorical_columns)
    y_train = y_train.astype(int)

    if y_train.nunique() <= 1:
        raise ValueError("The target 'y_train' needs to have more than 1 class.")

    return X_train, X_train_encoded, y_train, categorical_columns

# Preprocessing function for the uploaded testing dataset
def preprocess_testing_data(data, train_columns):
    data.columns = data.columns.str.strip()
    X_test = data.drop(columns=['Fall'])
    y_test = data["Fall"].map({'No': 0, 'Yes': 1})

    # Handle categorical features in the testing dataset
    categorical_columns = X_test.select_dtypes(include=['object']).columns
    X_test_encoded = pd.get_dummies(X_test, columns=categorical_columns)

    # Align test set columns with train set columns (to avoid mismatch after get_dummies)
    X_test_encoded = X_test_encoded.reindex(columns=train_columns, fill_value=0)
    y_test = y_test.astype(int)

    if y_test.nunique() <= 1:
        raise ValueError("The target 'y_test' needs to have more than 1 class.")

    return X_test, X_test_encoded, y_test

# Recursive Feature Elimination (RFE) and Chi-Square testing function
def recursive_feature_elimination_with_chi_square(X_train, y_train, model, n_features=40):
    # Step 1: Perform Recursive Feature Elimination (RFE)
    rfe = RFE(model, n_features_to_select=n_features)
    rfe.fit(X_train, y_train)

    # DataFrame for feature rankings
    feature_ranking_df = pd.DataFrame({
        'Feature': X_train.columns, 
        'Ranking': rfe.ranking_
    }).sort_values(by='Ranking')

    # Plot feature rankings
    plt.figure(figsize=(15, 25))
    sns.barplot(x='Ranking', y='Feature', data=feature_ranking_df, palette='viridis')
    plt.title('RFE Importance Rankings (Top Features)', fontsize=14)
    plt.xlabel('Ranking', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()

    feature_plot_path = os.path.join(app.config['STATIC_FOLDER'], 'feature_ranking_plot.png')
    plt.savefig(feature_plot_path)
    plt.close()

    # Step 2: Chi-Square test for top-ranked categorical features
    chi_square_results = []
    top_features = feature_ranking_df[feature_ranking_df['Ranking'] == 1]['Feature'].tolist()

    # Collect feature names and p-values for plotting
    feature_names = []
    p_values = []

    for feature in top_features:
        # Check if the feature is categorical or has limited unique values
        if X_train[feature].dtype == 'object' or X_train[feature].nunique() <= 10:
            contingency_table = pd.crosstab(X_train[feature], y_train)

            # Chi-Square test
            chi2, p, dof, expected = chi2_contingency(contingency_table)

            # Append results for plotting
            feature_names.append(feature)
            p_values.append(p)

            # Set alpha and interpret the result
            alpha = 0.05
            significance = 'Yes' if p <= alpha else 'No'
            chi_square_results.append((feature, p, significance))

    # Plot Chi-Square p-values
    plt.figure(figsize=(10, 8))
    sns.barplot(x=p_values, y=feature_names, palette='magma')
    plt.axvline(x=0.05, color='red', linestyle='--', label='Significance Threshold (p=0.05)')
    plt.xlabel('P-Value', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title('Chi-Square Test Results (P-Values for Categorical Features)', fontsize=14)
    plt.legend()
    plt.tight_layout()

    chi_square_plot_path = os.path.join(app.config['STATIC_FOLDER'], 'chi_square_plot.png')
    plt.savefig(chi_square_plot_path)
    plt.close()

    # Step 3: PCA on top-ranked features from RFE and Chi-Square
    X_top_features = X_train[top_features]
    pca = PCA(n_components=2)  # Reduce to 2 components for visualization
    pca_result = pca.fit_transform(X_top_features)

    plt.figure(figsize=(10, 8))
    plt.scatter(pca_result[:, 0], pca_result[:, 1], c=y_train, cmap='viridis', alpha=0.7)
    plt.colorbar(label='Fall')
    plt.title('PCA of Top-Ranked Features')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.tight_layout()

    pca_plot_path = os.path.join(app.config['STATIC_FOLDER'], 'pca_plot.png')
    plt.savefig(pca_plot_path)
    plt.close()

    return feature_plot_path, feature_ranking_df, chi_square_results, chi_square_plot_path, pca_plot_path

# Pie chart generation class
class PieChartGenerator:
    def __init__(self, data, output_folder):
        self.data = data
        self.output_folder = output_folder
        os.makedirs(self.output_folder, exist_ok=True)

    def generate_pie_chart(self, selected_feature):
        if selected_feature not in self.data.columns:
            raise ValueError(f"Column {selected_feature} does not exist in the data")
        
        value_counts = self.data[selected_feature].value_counts()
        labels = value_counts.index
        sizes = value_counts.values

        plt.figure(figsize=(8, 8))  
        plt.pie(
            sizes, 
            labels=labels, 
            autopct='%1.1f%%',  
            startangle=140, 
            colors=sns.color_palette('Set3'), 
            textprops={'fontsize': 14}  
        )
        
        # Add title to the pie chart
        plt.title(f"Distribution of {selected_feature}", fontsize=16)

        plt.axis('equal')
        pie_chart_path = os.path.join(self.output_folder, f"{selected_feature}_pie_chart.png")
        plt.savefig(pie_chart_path, bbox_inches='tight')
        plt.close()

        return pie_chart_path

# Training model function
def train_rf_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        criterion='gini',
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_fraction_leaf=0.0,
        max_features='sqrt',
        max_leaf_nodes=None,
        min_impurity_decrease=0.0,
        bootstrap=True,
        oob_score=False,
        n_jobs=None,
        verbose=0,
        warm_start=False,
        class_weight=None,
        ccp_alpha=0.0)
    model.fit(X_train, y_train)
    return model

# Plotting metrics and returning the plot path
def plot_metrics(y_test, y_pred, y_pred_prob):
    precision = precision_score(y_test, y_pred, average='macro')
    recall = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='macro')
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_prob)
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Sensitivity and Specificity
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    
    # Mean Absolute Error and Mean Squared Error
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    
    # Plot Confusion Matrix and Metrics
    plt.figure(figsize=(10, 7))
    plt.subplot(2, 2, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    
    plt.subplot(2, 2, 2)
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    plt.plot(fpr, tpr, label=f'ROC AUC = {roc_auc:.2f}')
    plt.title('ROC AUC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    
    plt.subplot(2, 2, 3)
    plt.bar(['Precision', 'Recall', 'F1', 'Accuracy', 'ROC AUC'], [precision, recall, f1, accuracy, roc_auc])
    plt.title('Metrics')
    
    plt.tight_layout()
    metrics_plot_path = os.path.join(app.config['STATIC_FOLDER'], 'metrics_plot.png')
    plt.savefig(metrics_plot_path)
    plt.close()
    
    return metrics_plot_path, precision, recall, f1, accuracy, roc_auc, sensitivity, specificity, mae, mse

# Explain model predictions using LIME
def explain_lime(model, X_train, X_test, num_samples=1):
    explainer = LimeTabularExplainer(X_train.values, feature_names=X_train.columns, class_names=['No Fall', 'Fall'], mode='classification')
    X_test_subset = X_test.iloc[:num_samples]
    plot_paths = []

    for i in range(X_test_subset.shape[0]):
    # Generate explanation
        explanation = explainer.explain_instance(
        X_test_subset.iloc[i].values, model.predict_proba, num_features=14
    )
    fig = explanation.as_pyplot_figure()

    # Increase figure size significantly
    fig.set_size_inches(5, 3)

    # Adjust font sizes explicitly
    plt.rcParams.update({
        'font.size': 14,           # General text font size
        'axes.titlesize': 14,      # Title font size
        'axes.labelsize': 14,      # Axis label font size
        'xtick.labelsize': 14,     # X-axis tick font size
        'ytick.labelsize': 14,     # Y-axis tick font size
        'legend.fontsize': 14,     # Legend font size
    })

    # Save the figure with very high resolution011
    
    lime_plot_path = os.path.join(app.config['STATIC_FOLDER'], f'lime_plot_{i}.png')
    fig.savefig(lime_plot_path, bbox_inches='tight', dpi=300)  # High DPI for sharpness
    plt.close(fig)  # Free memory after saving

    plot_paths.append(lime_plot_path)


    return plot_paths

@app.route('/')
def index():
    return render_template('index.html')

# Upload test data to test the model
@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return redirect(request.url)
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)
    if file:
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)
        data = pd.read_csv(file_path)

        # Preprocess both the hard-coded and uploaded datasets
        X_train_hardcoded, X_train_encoded, y_train_hardcoded, categorical_columns = preprocess_training_data()
        X_test, X_test_encoded, y_test = preprocess_testing_data(data, X_train_encoded.columns)

        # Resample the training data using RandomOverSampler
        ros = RandomOverSampler(random_state=42)
        X_train_resampled, y_train_resampled = ros.fit_resample(X_train_encoded, y_train_hardcoded)

        # Step 1: Perform RFE and Chi-Square Test
        feature_plot_path, feature_ranking_df, chi_square_results, chi_square_plot_path, pca_plot_path = recursive_feature_elimination_with_chi_square(
            X_train_resampled, y_train_resampled, RandomForestClassifier(random_state=42), n_features=40
        )

        # Extract the ranked features
        ranked_features = feature_ranking_df['Feature'].tolist()
        X_train_ranked = X_train_resampled[ranked_features]
        X_test_ranked = X_test_encoded[ranked_features]

        # Step 2: Train XGBoost Model
        xgb_model = xgb.XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        xgb_model.fit(X_train_ranked, y_train_resampled)

        # Get XGBoost predictions as new features
        xgb_train_predictions = xgb_model.predict_proba(X_train_ranked)[:, 1]
        xgb_test_predictions = xgb_model.predict_proba(X_test_ranked)[:, 1]

        # Add XGBoost predictions as features
        X_train_ranked['xgb_predictions'] = xgb_train_predictions
        X_test_ranked['xgb_predictions'] = xgb_test_predictions

        # Step 3: Train Random Forest Classifier with 3-fold CV and 5 trees
        rf_model = RandomForestClassifier(
            n_estimators=100, 
            random_state=42)
        cv = KFold(
            n_splits=10, 
            shuffle=True, 
            random_state=42)

        # Train the RF model using 3-fold cross-validation
        for train_index, val_index in cv.split(X_train_ranked):
            X_train, X_val = X_train_ranked.iloc[train_index], X_train_ranked.iloc[val_index]
            y_train, y_val = y_train_resampled.iloc[train_index], y_train_resampled.iloc[val_index]
            rf_model.fit(X_train, y_train)

            # Step 4: Compute metrics with the Random Forest model
            y_pred = rf_model.predict(X_test_ranked)
            y_pred_prob = rf_model.predict_proba(X_test_ranked)[:, 1]
            metrics_plot_path, precision, recall, f1, accuracy, roc_auc, sensitivity, specificity, mae, mse = plot_metrics(y_test, y_pred, y_pred_prob)

            # Step 5: Generate LIME explanations
            explanation_plot_paths = explain_lime(rf_model, X_train_ranked, X_test_ranked)

            # Generate pie charts for categorical features present in the dataset
            pie_chart_generator = PieChartGenerator(data, app.config['STATIC_FOLDER'])
            all_pie_chart_paths = [
                pie_chart_generator.generate_pie_chart(feature) 
                for feature in categorical_columns if feature in data.columns
            ]

            # Generate additional pie charts from features in Chi-Square test results that exist in the dataset
            chi_square_pie_chart_paths = [
                pie_chart_generator.generate_pie_chart(result[0]) 
                for result in chi_square_results if result[2] == 'Yes' and result[0] in data.columns
            ]

            # Step 6: Store results in session for display
            session['results'] = {
                'metrics_plot_path': metrics_plot_path,
                'feature_plot_path': feature_plot_path,
                'chi_square_plot_path': chi_square_plot_path,
                'explanation_plot_paths': explanation_plot_paths,
                'pca_plot_path': pca_plot_path,
                'chi_square_results': chi_square_results,
                'pie_chart_paths': all_pie_chart_paths,  # Store all pie chart paths
                'chi_square_pie_chart_paths': chi_square_pie_chart_paths,  # Store Chi-Square pie chart paths
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'accuracy': accuracy,
                'roc_auc': roc_auc,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'mae': mae,
                'mse': mse
            }

        return redirect(url_for('results'))
        return redirect(url_for('index'))

@app.route('/results')
def results():
    if 'results' not in session:
        return redirect(url_for('index'))  # Redirect to home if results are not in session
    
    results = session['results']  # Retrieve the results from session
    return render_template('results.html',
                           metrics_plot_path=results['metrics_plot_path'],
                           explanation_plot_paths=results['explanation_plot_paths'],
                           feature_plot_path=results['feature_plot_path'],
                           chi_square_plot_path=results['chi_square_plot_path'],  # Pass chi-square plot path     
                           pca_plot_path=results['pca_plot_path'],
                           precision=results['precision'],
                           recall=results['recall'],
                           f1_score=results['f1_score'],
                           accuracy=results['accuracy'],
                           sensitivity=results['sensitivity'],
                           specificity=results['specificity'],
                           mae=results['mae'],
                           mse=results['mse'],
                           roc_auc=results['roc_auc']
                           )

@app.route('/predict')
def predict():
    return render_template('predict.html')

@app.route('/piecharts')
def piecharts():
    if 'results' not in session:
        return redirect(url_for('index'))
    
    results = session['results']
    return render_template('piecharts.html', 
                           pie_chart_paths=results['pie_chart_paths'],
                           chi_square_pie_chart_paths=results['chi_square_pie_chart_paths'])

@app.route('/metrics')
def metrics():
    if 'results' not in session:
        return redirect(url_for('index'))
    metrics_plot_path = session['results']['metrics_plot_path']
    return render_template('metrics.html', metrics_plot_path=metrics_plot_path)

@app.route('/top_features')
def top_features():
    if 'results' not in session:
        return redirect(url_for('index'))
    
    # Retrieve the chi_square_results from the session
    chi_square_results = session['results']['chi_square_results']

    # Pagination logic
    page = request.args.get('page', 1, type=int)
    items_per_page = 10
    total_items = len(chi_square_results)
    total_pages = math.ceil(total_items / items_per_page)
    
    # Calculate the items to display on the current page
    start = (page - 1) * items_per_page
    end = start + items_per_page
    chi_square_results_paginated = chi_square_results[start:end]
    
    feature_plot_path = session['results']['feature_plot_path']
    chi_square_plot_path = session['results']['chi_square_plot_path']
    return render_template('top_features.html', 
                           chi_square_results=chi_square_results_paginated,
                           current_page=page,
                           total_pages=total_pages,
                           feature_plot_path=feature_plot_path,
                           chi_square_plot_path=chi_square_plot_path)

@app.route('/summary')
def summary():
    return render_template('summary.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/login')
def login():
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)
    #webview.start()
