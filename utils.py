import os
import matplotlib.pyplot as plt
import lime.lime_tabular
import shap
import pandas as pd
from flask import current_app as app

def preprocess_data_for_lime(X):
    """
    Preprocess the data to ensure all features are numeric and suitable for LIME.
    Converts boolean features to integers (0, 1) and checks categorical features.
    """
    # Convert boolean features to integers
    X = X.applymap(lambda x: 1 if x is True else (0 if x is False else x))

    # Ensure all data is numeric
    if not all(X.dtypes.apply(pd.api.types.is_numeric_dtype)):
        raise ValueError("All features must be numeric. Please convert categorical features appropriately.")
    
    return X

def explain_model(model, X_train, X_test, explanation_type='LIME', num_samples=5):
    plot_paths = []

    # Preprocess data
    X_train = preprocess_data_for_lime(X_train)
    X_test = preprocess_data_for_lime(X_test)

    if explanation_type == 'LIME':
        explainer = lime.lime_tabular.LimeTabularExplainer(
            X_train.values, 
            feature_names=X_train.columns, 
            class_names=['No Fall', 'Fall'], 
            mode='classification'
        )
        X_test_subset = X_test.iloc[:num_samples]
        lime_explanations = [
            explainer.explain_instance(
                X_test_subset.iloc[i].values, 
                model.predict_proba, 
                num_features=6
            ) for i in range(X_test_subset.shape[0])
        ]

        for i, explanation in enumerate(lime_explanations):
            fig = explanation.as_pyplot_figure()
            plot_path = os.path.join(app.config['STATIC_FOLDER'], f'lime_summary_plot_{i}.png')
            fig.savefig(plot_path)
            plt.close(fig)
            plot_paths.append(f'lime_summary_plot_{i}.png')

    else:  # Use SHAP
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        if isinstance(shap_values, list):
            shap_values_single = shap_values[0]
            base_value = explainer.expected_value[0]
        else:
            shap_values_single = shap_values
            base_value = explainer.expected_value

        plt.figure()
        shap.waterfall_plot(shap.Explanation(values=shap_values_single[0], base_values=base_value, data=X_test.iloc[0, :]))
        waterfall_plot_path = os.path.join(app.config['STATIC_FOLDER'], 'shap_waterfall_plot.png')
        plt.savefig(waterfall_plot_path)
        plt.close()
        plot_paths.append(waterfall_plot_path)

        plt.figure()
        shap.force_plot(base_value, shap_values_single[0], X_test.iloc[0, :], matplotlib=True)
        force_plot_path = os.path.join(app.config['STATIC_FOLDER'], 'shap_force_plot.png')
        plt.savefig(force_plot_path, bbox_inches='tight')
        plt.close()
        plot_paths.append(force_plot_path)

        plt.figure()
        shap.summary_plot(shap_values_single, X_test, plot_type="bar")
        bar_plot_path = os.path.join(app.config['STATIC_FOLDER'], 'shap_bar_plot.png')
        plt.savefig(bar_plot_path)
        plt.close()
        plot_paths.append(bar_plot_path)

        plt.figure()
        shap.summary_plot(shap_values_single, X_test)
        beeswarm_plot_path = os.path.join(app.config['STATIC_FOLDER'], 'shap_beeswarm_plot.png')
        plt.savefig(beeswarm_plot_path)
        plt.close()
        plot_paths.append(beeswarm_plot_path)

    return plot_paths
