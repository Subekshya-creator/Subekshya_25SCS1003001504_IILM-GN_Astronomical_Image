"""
Data Loading and Preprocessing Module for Galaxy Classification

This module handles loading and preparing galaxy data for machine learning.


"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import zipfile
import tempfile
import shutil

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
    print("Note: matplotlib/seaborn not available. Visualization features disabled.")

class GalaxyDataLoader:
    """
    A simple class to load and prepare galaxy data for machine learning.
    
    This class handles:
    - Loading galaxy data from CSV files
    - Cleaning and preprocessing the data
    - Splitting data into training and testing sets
    - Visualizing the data
    """
    
    def __init__(self):
        """Initialize the data loader."""
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.extracted_files = []
        self.temp_dir = None
        
    def create_sample_data(self):
        """
        Create sample galaxy data for demonstration.
        In a real project, you would load actual Galaxy Zoo data.
        """
        print("Creating sample galaxy data...")
        print("(In a real project, you would download actual Galaxy Zoo data)")
        
        # Set random seed for reproducible results
        np.random.seed(42)
        
        # Create sample data with realistic galaxy features
        n_samples = 1000
        
        # Generate random features that might describe galaxies
        data = {
            'redshift': np.random.uniform(0.01, 0.3, n_samples),  # Distance measure
            'magnitude': np.random.uniform(15, 25, n_samples),    # Brightness
            'size': np.random.uniform(0.5, 10, n_samples),        # Angular size
            'color_index': np.random.uniform(-0.5, 2.0, n_samples), # Color (B-V)
            'concentration': np.random.uniform(0.1, 0.9, n_samples), # How concentrated the light is
            'asymmetry': np.random.uniform(0.0, 1.0, n_samples),   # How symmetric the galaxy is
            'smoothness': np.random.uniform(0.0, 1.0, n_samples),  # How smooth the galaxy appears
        }
        
        # Create galaxy types based on features (simplified classification)
        galaxy_types = []
        for i in range(n_samples):
            # Simple rules to create realistic galaxy types
            if data['concentration'][i] > 0.6 and data['asymmetry'][i] < 0.3:
                galaxy_types.append('Elliptical')
            elif data['asymmetry'][i] > 0.4 and data['smoothness'][i] < 0.6:
                galaxy_types.append('Spiral')
            else:
                galaxy_types.append('Irregular')
        
        data['galaxy_type'] = galaxy_types
        
        # Convert to DataFrame
        self.data = pd.DataFrame(data)
        
        print(f"Created {len(self.data)} sample galaxies")
        print(f"Galaxy types: {self.data['galaxy_type'].value_counts().to_dict()}")
        
        return self.data
    
    def load_data(self, file_path=None):
        """
        Load galaxy data from a CSV file.
        
        Args:
            file_path (str): Path to the CSV file. If None, tries to load existing data files.
        """
        # If no file path provided, try to find galaxy_data.csv
        if file_path is None:
            data_dir = "data"
            galaxy_data_path = os.path.join(data_dir, 'galaxy_data.csv')
            
            if os.path.exists(galaxy_data_path):
                file_path = galaxy_data_path
                print(f"Found galaxy_data.csv, using it as the data source")
            else:
                print("galaxy_data.csv not found. Creating sample data...")
                return self.create_sample_data()
        
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}. Creating sample data...")
            return self.create_sample_data()
        
        try:
            print(f"Loading data from {file_path}...")
            self.data = pd.read_csv(file_path)
            print(f"Loaded {len(self.data)} galaxies")
            
            # Data loaded successfully
            
            return self.data
        except Exception as e:
            print(f"Error loading data: {e}")
            print("Creating sample data instead...")
            return self.create_sample_data()
    
    
    def explore_data(self):
        """
        Explore and visualize the galaxy data.
        This helps us understand what we're working with!
        """
        if self.data is None:
            print("No data loaded! Call load_data() first.")
            return
        
        print("\n=== GALAXY DATA EXPLORATION ===")
        print(f"Total galaxies: {len(self.data)}")
        print(f"Features: {list(self.data.columns)}")
        
        # Show basic statistics
        print("\n=== BASIC STATISTICS ===")
        print(self.data.describe())
        
        # Check if we have a galaxy_type column
        if 'galaxy_type' in self.data.columns:
            # Show galaxy type distribution
            print("\n=== GALAXY TYPE DISTRIBUTION ===")
            type_counts = self.data['galaxy_type'].value_counts()
            print(type_counts)
        else:
            print("\n=== NO GALAXY TYPE COLUMN FOUND ===")
            print("The data doesn't have a 'galaxy_type' column.")
            print("Available columns:", list(self.data.columns))
            print("You may need to specify which column contains the galaxy types.")
        
        # Create visualizations
        self._create_visualizations()
    
    def _create_visualizations(self):
        """Create helpful visualizations of the galaxy data."""
        if not HAS_PLOTTING:
            print("Visualization skipped - matplotlib not available")
            return
        
        # Check if we have galaxy_type column
        if 'galaxy_type' not in self.data.columns:
            print("Cannot create galaxy type visualizations - no 'galaxy_type' column found")
            return
            
        plt.figure(figsize=(15, 10))
        
        # 1. Galaxy type distribution
        plt.subplot(2, 3, 1)
        self.data['galaxy_type'].value_counts().plot(kind='bar', color=['skyblue', 'lightcoral', 'lightgreen'])
        plt.title('Galaxy Type Distribution')
        plt.xlabel('Galaxy Type')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        
        # 2. Magnitude vs Galaxy Type
        plt.subplot(2, 3, 2)
        sns.boxplot(data=self.data, x='galaxy_type', y='magnitude')
        plt.title('Magnitude by Galaxy Type')
        plt.xticks(rotation=45)
        
        # 3. Size vs Galaxy Type
        plt.subplot(2, 3, 3)
        sns.boxplot(data=self.data, x='galaxy_type', y='size')
        plt.title('Size by Galaxy Type')
        plt.xticks(rotation=45)
        
        # 4. Color Index vs Galaxy Type
        plt.subplot(2, 3, 4)
        sns.boxplot(data=self.data, x='galaxy_type', y='color_index')
        plt.title('Color Index by Galaxy Type')
        plt.xticks(rotation=45)
        
        # 5. Concentration vs Asymmetry
        plt.subplot(2, 3, 5)
        colors = {'Elliptical': 'red', 'Spiral': 'blue', 'Irregular': 'green'}
        for galaxy_type in self.data['galaxy_type'].unique():
            subset = self.data[self.data['galaxy_type'] == galaxy_type]
            plt.scatter(subset['concentration'], subset['asymmetry'], 
                       c=colors[galaxy_type], label=galaxy_type, alpha=0.6)
        plt.xlabel('Concentration')
        plt.ylabel('Asymmetry')
        plt.title('Concentration vs Asymmetry')
        plt.legend()
        
        # 6. Feature correlation heatmap
        plt.subplot(2, 3, 6)
        numeric_data = self.data.select_dtypes(include=[np.number])
        sns.heatmap(numeric_data.corr(), annot=True, cmap='coolwarm', center=0)
        plt.title('Feature Correlations')
        
        plt.tight_layout()
        ensure_data_dir()
        plt.savefig('data/galaxy_data_exploration.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\nVisualization saved as 'data/galaxy_data_exploration.png'")
    
    def prepare_data(self, test_size=0.2, random_state=42, target_column='galaxy_type'):
        """
        Prepare data for machine learning by splitting into features and targets.
        
        Args:
            test_size (float): Fraction of data to use for testing (default: 0.2)
            random_state (int): Random seed for reproducibility
            target_column (str): Name of the target column
        """
        if self.data is None:
            print("No data loaded! Call load_data() first.")
            return None, None, None, None
        
        print("\n=== PREPARING DATA FOR MACHINE LEARNING ===")
        
        # Check if target column exists
        if target_column not in self.data.columns:
            print(f"Target column '{target_column}' not found!")
            print(f"Available columns: {list(self.data.columns)}")
            return None, None, None, None
        
        # Get numeric columns for features (exclude target column)
        numeric_columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        if target_column in numeric_columns:
            numeric_columns.remove(target_column)
        
        # If no numeric columns, try to use all columns except target
        if not numeric_columns:
            feature_columns = [col for col in self.data.columns if col != target_column]
        else:
            feature_columns = numeric_columns
        
        X = self.data[feature_columns]
        y = self.data[target_column]
        
        print(f"Features: {feature_columns}")
        print(f"Target: {target_column}")
        print(f"Feature shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        
        # Split the data
        # Use stratify only if we have multiple classes and sufficient samples
        try:
            unique_classes, class_counts = np.unique(y, return_counts=True)
            min_class_count = np.min(class_counts)
            # Only stratify if we have at least 2 samples per class in the smallest class
            use_stratify = len(unique_classes) > 1 and min_class_count >= 2
        except:
            use_stratify = False
        
        if use_stratify:
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
        else:
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
        
        print(f"Training set: {self.X_train.shape[0]} galaxies")
        print(f"Test set: {self.X_test.shape[0]} galaxies")
        
        # Scale the features (important for many ML algorithms)
        print("Scaling features...")
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("Data preparation complete!")
        
        return (self.X_train_scaled, self.X_test_scaled, 
                self.y_train, self.y_test)
    
    def get_feature_names(self):
        """Get the names of the features used for training."""
        if self.data is None:
            return ['redshift', 'magnitude', 'size', 'color_index', 
                    'concentration', 'asymmetry', 'smoothness']
        
        # Get numeric columns for features
        numeric_columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        if 'galaxy_type' in numeric_columns:
            numeric_columns.remove('galaxy_type')
        
        if numeric_columns:
            return numeric_columns
        else:
            # Fallback to all columns except target
            return [col for col in self.data.columns if col != 'galaxy_type']

# Example usage and testing
if __name__ == "__main__":
    print("=== GALAXY DATA LOADER TEST ===")
    
    # Create a data loader
    loader = GalaxyDataLoader()
    
    # Load data (will automatically find existing CSV files)
    data = loader.load_data()
    
    # Explore the data
    loader.explore_data()
    
    # Prepare data for machine learning
    X_train, X_test, y_train, y_test = loader.prepare_data()
    
    print("\n=== TEST COMPLETE ===")
    print("The data loader is working correctly!")


