"""
Galaxy Classification Model Evaluation

This module provides comprehensive evaluation tools for the galaxy classification models.

"""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report)
from sklearn.model_selection import learning_curve, validation_curve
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

class GalaxyModelEvaluator:
    """
    A comprehensive evaluator for galaxy classification models.
    
    This class provides:
    - Model performance metrics
    - Learning curves
    - Error analysis
    - Comparison between models
    """
    
    def __init__(self, model_path=None, model=None):
        """
        Initialize the evaluator.
        
        Args:
            model_path: Path to saved model file
            model: Trained model object
        """
        self.model = model
        if model_path and os.path.exists(model_path):
            self.model = joblib.load(model_path)
            print(f"Loaded model from {model_path}")
    
    def evaluate_model(self, X_test, y_test, model_name="Model"):
        """
        Evaluate a single model and return comprehensive metrics.
        
        Args:
            X_test: Test features
            y_test: Test labels
            model_name: Name of the model for display
        
        Returns:
            Dictionary of evaluation metrics
        """
        if self.model is None:
            raise ValueError("No model loaded! Provide model_path or model parameter.")
        
        print(f"\n=== EVALUATING {model_name.upper()} ===")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted')
        }
        
        # Print results
        print(f"Accuracy: {metrics['accuracy']:.3f}")
        print(f"Precision: {metrics['precision']:.3f}")
        print(f"Recall: {metrics['recall']:.3f}")
        print(f"F1-Score: {metrics['f1_score']:.3f}")
        
        # Detailed classification report
        print(f"\nDetailed Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        # Get unique classes - handle both numpy arrays and pandas Series
        if hasattr(y_test, 'unique'):
            classes = y_test.unique()
        else:
            classes = np.unique(y_test)
        self._plot_confusion_matrix(cm, model_name, classes)
        
        return metrics
    
    def _plot_confusion_matrix(self, cm, model_name, classes):
        """Plot confusion matrix with better visualization."""
        if not HAS_PLOTTING:
            print("Confusion matrix visualization skipped - matplotlib not available")
            return
            
        plt.figure(figsize=(8, 6))
        
        # Create heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=classes, yticklabels=classes,
                   cbar_kws={'label': 'Number of Galaxies'})
        
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted Galaxy Type')
        plt.ylabel('Actual Galaxy Type')
        
        # Add percentage annotations
        total = cm.sum()
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                percentage = (cm[i, j] / total) * 100
                plt.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)', 
                        ha='center', va='center', fontsize=8, color='red')
        
        plt.tight_layout()
        ensure_data_dir()
        plt.savefig(f'data/confusion_matrix_{model_name.lower().replace(" ", "_")}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_learning_curve(self, X, y, model_name="Model", cv=5):
        """
        Plot learning curves to show how model performance changes with training size.
        
        Args:
            X: Features
            y: Labels
            model_name: Name for the plot
            cv: Number of cross-validation folds
        """
        if not HAS_PLOTTING:
            print("Learning curve visualization skipped - matplotlib not available")
            return
            
        print(f"\n=== LEARNING CURVE FOR {model_name.upper()} ===")
        
        # Calculate learning curve
        train_sizes, train_scores, val_scores = learning_curve(
            self.model, X, y, cv=cv, n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 10),
            scoring='accuracy'
        )
        
        # Calculate means and standard deviations
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        # Plot
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                        alpha=0.1, color='blue')
        
        plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                        alpha=0.1, color='red')
        
        plt.title(f'Learning Curve - {model_name}')
        plt.xlabel('Training Set Size')
        plt.ylabel('Accuracy Score')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        ensure_data_dir()
        plt.savefig(f'data/learning_curve_{model_name.lower().replace(" ", "_")}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_validation_curve(self, X, y, param_name, param_range, model_name="Model", cv=5):
        """
        Plot validation curves to find optimal hyperparameters.
        
        Args:
            X: Features
            y: Labels
            param_name: Name of parameter to vary
            param_range: Range of parameter values
            model_name: Name for the plot
            cv: Number of cross-validation folds
        """
        if not HAS_PLOTTING:
            print("Validation curve visualization skipped - matplotlib not available")
            return
            
        print(f"\n=== VALIDATION CURVE FOR {model_name.upper()} ===")
        print(f"Parameter: {param_name}")
        
        # Calculate validation curve
        train_scores, val_scores = validation_curve(
            self.model, X, y, param_name=param_name, param_range=param_range,
            cv=cv, scoring='accuracy', n_jobs=-1
        )
        
        # Calculate means and standard deviations
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        # Plot
        plt.figure(figsize=(10, 6))
        plt.plot(param_range, train_mean, 'o-', color='blue', label='Training Score')
        plt.fill_between(param_range, train_mean - train_std, train_mean + train_std, 
                        alpha=0.1, color='blue')
        
        plt.plot(param_range, val_mean, 'o-', color='red', label='Validation Score')
        plt.fill_between(param_range, val_mean - val_std, val_mean + val_std, 
                        alpha=0.1, color='red')
        
        plt.title(f'Validation Curve - {model_name}')
        plt.xlabel(param_name)
        plt.ylabel('Accuracy Score')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xscale('log') if param_name in ['C', 'gamma'] else None
        plt.tight_layout()
        ensure_data_dir()
        plt.savefig(f'data/validation_curve_{model_name.lower().replace(" ", "_")}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_errors(self, X_test, y_test, feature_names):
        """
        Analyze misclassified galaxies to understand model weaknesses.
        
        Args:
            X_test: Test features
            y_test: Test labels
            feature_names: Names of features
        """
        print("\n=== ERROR ANALYSIS ===")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Find misclassified samples
        misclassified = y_test != y_pred
        misclassified_indices = np.where(misclassified)[0]
        
        print(f"Total misclassified galaxies: {len(misclassified_indices)}")
        print(f"Error rate: {len(misclassified_indices) / len(y_test):.3f}")
        
        if len(misclassified_indices) == 0:
            print("🎉 Perfect classification! No errors to analyze.")
            return
        
        # Analyze error patterns
        error_df = pd.DataFrame({
            'true_type': y_test[misclassified_indices],
            'predicted_type': y_pred[misclassified_indices]
        })
        
        print("\nError patterns:")
        error_patterns = error_df.groupby(['true_type', 'predicted_type']).size()
        print(error_patterns)
        
        # Plot error patterns (only if plotting is available and we have errors)
        if HAS_PLOTTING and len(error_patterns) > 0:
            try:
                plt.figure(figsize=(10, 6))
                error_patterns_unstacked = error_patterns.unstack(fill_value=0)
                error_patterns_unstacked.plot(kind='bar', stacked=True)
                plt.title('Error Patterns: True vs Predicted Types')
                plt.xlabel('True Galaxy Type')
                plt.ylabel('Number of Errors')
                plt.legend(title='Predicted Type')
                plt.xticks(rotation=45)
                plt.tight_layout()
                ensure_data_dir()
                plt.savefig('data/error_patterns.png', dpi=300, bbox_inches='tight')
                plt.show()
            except Exception as e:
                print(f"Could not plot error patterns: {e}")
        
        # Analyze feature distributions for errors
        self._plot_error_feature_analysis(X_test, y_test, y_pred, feature_names)
    
    def _plot_error_feature_analysis(self, X_test, y_test, y_pred, feature_names):
        """Plot feature distributions for correct vs incorrect predictions."""
        if not HAS_PLOTTING:
            print("Error feature analysis visualization skipped - matplotlib not available")
            return
            
        misclassified = y_test != y_pred
        
        # Check if there are any misclassified samples
        if not np.any(misclassified):
            print("No misclassified samples to analyze in feature distributions.")
            return
        
        try:
            fig, axes = plt.subplots(2, 4, figsize=(16, 8))
            axes = axes.flatten()
            
            for i, feature in enumerate(feature_names):
                if i >= len(axes):
                    break
                    
                # Plot distributions
                correct_samples = X_test[~misclassified, i] if np.any(~misclassified) else []
                incorrect_samples = X_test[misclassified, i] if np.any(misclassified) else []
                
                if len(correct_samples) > 0:
                    axes[i].hist(correct_samples, alpha=0.7, label='Correct', bins=20)
                if len(incorrect_samples) > 0:
                    axes[i].hist(incorrect_samples, alpha=0.7, label='Incorrect', bins=20)
                axes[i].set_title(f'{feature}')
                axes[i].set_xlabel('Feature Value')
                axes[i].set_ylabel('Frequency')
                axes[i].legend()
            
            # Remove empty subplots
            for i in range(len(feature_names), len(axes)):
                fig.delaxes(axes[i])
            
            plt.suptitle('Feature Distributions: Correct vs Incorrect Predictions')
            plt.tight_layout()
            ensure_data_dir()
            plt.savefig('data/error_feature_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
        except Exception as e:
            print(f"Could not plot error feature analysis: {e}")
    
    def compare_models(self, models_dict, X_test, y_test):
        """
        Compare multiple models side by side.
        
        Args:
            models_dict: Dictionary of {name: model} pairs
            X_test: Test features
            y_test: Test labels
        """
        print("\n=== MODEL COMPARISON ===")
        
        results = {}
        
        for name, model in models_dict.items():
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            results[name] = accuracy
            print(f"{name}: {accuracy:.3f}")
        
        # Plot comparison
        plt.figure(figsize=(10, 6))
        names = list(results.keys())
        accuracies = list(results.values())
        
        bars = plt.bar(names, accuracies, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
        plt.title('Model Comparison - Accuracy Scores')
        plt.xlabel('Model')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.3f}', ha='center', va='bottom')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        ensure_data_dir()
        plt.savefig('data/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return results

# Example usage and testing
if __name__ == "__main__":
    print("=== GALAXY MODEL EVALUATOR TEST ===")
    
    # This would normally be used with real trained models
    print("This module contains the GalaxyModelEvaluator class.")
    print("Use it to evaluate your trained galaxy classification models!")
    print("\nExample usage:")
    print("1. Load a trained model")
    print("2. Call evaluate_model() with test data")
    print("3. Use plot_learning_curve() to see training progress")
    print("4. Use analyze_errors() to understand mistakes")
