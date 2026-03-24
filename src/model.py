"""
Galaxy Classification Machine Learning Model

This module contains the machine learning model for classifying galaxies.

"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
import joblib
import os

def ensure_data_dir():
    """Ensure the data directory exists."""
    data_dir = "data"
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    return data_dir

# Optional imports for visualization
try:
    import matplotlib.pyplot as plt  # type: ignore
    import seaborn as sns  # type: ignore
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False

class GalaxyClassifier:
    """
    A simple galaxy classification system using multiple machine learning algorithms.
    
    This class allows you to:
    - Train different ML models
    - Compare their performance
    - Make predictions on new galaxies
    - Save and load trained models
    """
    
    def __init__(self):
        """Initialize the galaxy classifier with multiple models."""
        self.models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(kernel='rbf', random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
        }
        
        self.trained_models = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None
        
    def train_models(self, X_train, y_train, X_test, y_test, feature_names):
        """
        Train all the machine learning models and compare their performance.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features  
            y_test: Test labels
            feature_names: Names of the features
        """
        self.feature_names = feature_names
        
        print("=== TRAINING GALAXY CLASSIFICATION MODELS ===")
        print(f"Training on {X_train.shape[0]} galaxies")
        print(f"Testing on {X_test.shape[0]} galaxies")
        print(f"Features: {feature_names}")
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\n--- Training {name} ---")
            
            # Train the model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate accuracy
            accuracy = accuracy_score(y_test, y_pred)
            results[name] = accuracy
            
            # Store the trained model
            self.trained_models[name] = model
            
            print(f"{name} Accuracy: {accuracy:.3f}")
        
        # Find the best model
        self.best_model_name = max(results, key=results.get)
        self.best_model = self.trained_models[self.best_model_name]
        
        print(f"\n=== BEST MODEL: {self.best_model_name} ===")
        print(f"Accuracy: {results[self.best_model_name]:.3f}")
        
        # Show detailed results for the best model
        self._show_detailed_results(X_test, y_test, self.best_model_name)
        
        return results
    
    def _show_detailed_results(self, X_test, y_test, model_name):
        """Show detailed classification results for the best model."""
        model = self.trained_models[model_name]
        y_pred = model.predict(X_test)
        
        print(f"\n=== DETAILED RESULTS FOR {model_name.upper()} ===")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion matrix
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        # Create visualization (skip if plotting not available)
        if HAS_PLOTTING:
            # Get unique classes - handle both numpy arrays and pandas Series
            if hasattr(y_test, 'unique'):
                classes = y_test.unique()
            else:
                classes = np.unique(y_test)
            self._plot_confusion_matrix(cm, model_name, classes)
        else:
            print("Visualization skipped - matplotlib not available")
        
        # Feature importance (if available)
        if hasattr(model, 'feature_importances_') and HAS_PLOTTING:
            self._plot_feature_importance(model, model_name)
        elif hasattr(model, 'feature_importances_'):
            print("Feature importance available but visualization skipped - matplotlib not available")
    
    def _plot_confusion_matrix(self, cm, model_name, classes):
        """Plot the confusion matrix."""
        if not HAS_PLOTTING:
            print("Confusion matrix visualization skipped - matplotlib not available")
            return
            
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=classes, yticklabels=classes)
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted Galaxy Type')
        plt.ylabel('Actual Galaxy Type')
        plt.tight_layout()
        ensure_data_dir()
        plt.savefig(f'data/confusion_matrix_{model_name.lower().replace(" ", "_")}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def _plot_feature_importance(self, model, model_name):
        """Plot feature importance if the model supports it."""
        if not HAS_PLOTTING:
            print("Feature importance visualization skipped - matplotlib not available")
            return
            
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            feature_names = self.feature_names
            
            # Create a DataFrame for easier plotting
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=True)
            
            # Plot
            plt.figure(figsize=(10, 6))
            plt.barh(importance_df['feature'], importance_df['importance'])
            plt.title(f'Feature Importance - {model_name}')
            plt.xlabel('Importance')
            plt.tight_layout()
            ensure_data_dir()
            plt.savefig(f'data/feature_importance_{model_name.lower().replace(" ", "_")}.png', 
                       dpi=300, bbox_inches='tight')
            plt.show()
    
    def predict(self, galaxy_features, model_name=None):
        """
        Predict the galaxy type for given features.
        
        Args:
            galaxy_features: Array of galaxy features
            model_name: Name of model to use (if None, uses best model)
        
        Returns:
            Predicted galaxy type
        """
        if model_name is None:
            model_name = self.best_model_name
        
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not found!")
        
        model = self.trained_models[model_name]
        
        # Ensure features are in the right format
        if len(galaxy_features.shape) == 1:
            galaxy_features = galaxy_features.reshape(1, -1)
        
        prediction = model.predict(galaxy_features)[0]
        confidence = self._get_prediction_confidence(model, galaxy_features)
        
        return prediction, confidence
    
    def _get_prediction_confidence(self, model, galaxy_features):
        """Get prediction confidence (probability) if available."""
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(galaxy_features)[0]
            max_prob = np.max(probabilities)
            return max_prob
        else:
            return None
    
    def predict_multiple(self, galaxies_df, model_name=None):
        """
        Predict galaxy types for multiple galaxies.
        
        Args:
            galaxies_df: DataFrame with galaxy features
            model_name: Name of model to use
        
        Returns:
            DataFrame with predictions and confidence scores
        """
        if model_name is None:
            model_name = self.best_model_name
        
        model = self.trained_models[model_name]
        
        # Make predictions
        predictions = model.predict(galaxies_df)
        
        # Get confidence scores if available
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(galaxies_df)
            confidences = np.max(probabilities, axis=1)
        else:
            confidences = [None] * len(predictions)
        
        # Create results DataFrame
        results = galaxies_df.copy()
        results['predicted_type'] = predictions
        results['confidence'] = confidences
        
        return results
    
    def cross_validate(self, X, y, cv=5):
        """
        Perform cross-validation to get more reliable performance estimates.
        
        Args:
            X: Features
            y: Labels
            cv: Number of cross-validation folds
        """
        print(f"\n=== CROSS-VALIDATION RESULTS (CV={cv}) ===")
        
        cv_results = {}
        
        for name, model in self.models.items():
            print(f"\nCross-validating {name}...")
            scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
            cv_results[name] = {
                'mean_accuracy': scores.mean(),
                'std_accuracy': scores.std(),
                'scores': scores
            }
            print(f"{name}: {scores.mean():.3f} (+/- {scores.std() * 2:.3f})")
        
        # Plot cross-validation results
        if HAS_PLOTTING:
            self._plot_cv_results(cv_results)
        else:
            print("Cross-validation visualization skipped - matplotlib not available")
        
        return cv_results
    
    def _plot_cv_results(self, cv_results):
        """Plot cross-validation results."""
        names = list(cv_results.keys())
        means = [cv_results[name]['mean_accuracy'] for name in names]
        stds = [cv_results[name]['std_accuracy'] for name in names]
        
        plt.figure(figsize=(10, 6))
        plt.bar(names, means, yerr=stds, capsize=5, alpha=0.7)
        plt.title('Cross-Validation Results')
        plt.ylabel('Accuracy')
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        plt.tight_layout()
        ensure_data_dir()
        plt.savefig('data/cross_validation_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, filepath, model_name=None):
        """Save the best model to a file."""
        if model_name is None:
            model_name = self.best_model_name
        
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not found!")
        
        model = self.trained_models[model_name]
        # Ensure directory exists
        dir_path = os.path.dirname(filepath)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path)
        joblib.dump(model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath, model_name):
        """Load a saved model."""
        model = joblib.load(filepath)
        self.trained_models[model_name] = model
        print(f"Model loaded from {filepath}")
        return model

# Example usage and testing
if __name__ == "__main__":
    print("=== GALAXY CLASSIFIER TEST ===")
    
    # This would normally be used with real data
    print("This module contains the GalaxyClassifier class.")
    print("Use it with your galaxy data to train and test models!")
    print("\nExample usage:")
    print("1. Create a GalaxyClassifier instance")
    print("2. Load your galaxy data")
    print("3. Call train_models() with your data")
    print("4. Use predict() to classify new galaxies")


