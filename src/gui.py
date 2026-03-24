"""
Galaxy Classification GUI

A simple graphical interface for the galaxy classification AI.

"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd
import joblib
import os
from data_loader import GalaxyDataLoader
from model import GalaxyClassifier

# Optional imports for plotting
try:
    import matplotlib.pyplot as plt  # type: ignore
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # type: ignore
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False
    print("Note: matplotlib not available. Plotting features disabled.")

class GalaxyClassificationGUI:
    """
    A simple GUI for galaxy classification.
    
    Features:
    - Load trained models
    - Input galaxy features manually
    - Upload CSV files for batch prediction
    - Visualize results
    - Educational information about galaxies
    """
    
    def __init__(self, root):
        """Initialize the GUI."""
        self.root = root
        self.root.title("🌌 Galaxy Classification AI 🌌")
        self.root.geometry("1000x700")
        self.root.configure(bg='#f0f0f0')
        
        # Initialize variables
        self.model = None
        self.model_name = "No Model Loaded"
        self.feature_names = ['redshift', 'magnitude', 'size', 'color_index', 
                             'concentration', 'asymmetry', 'smoothness']
        self.feature_entries = {}
        
        # Create the interface
        self.create_widgets()
        
        # Try to load a model automatically
        self.auto_load_model()
    
    def create_widgets(self):
        """Create all GUI widgets."""
        # Title
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=60)
        title_frame.pack(fill='x', padx=10, pady=5)
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(title_frame, text="🌌 Galaxy Classification AI 🌌", 
                              font=('Arial', 16, 'bold'), fg='white', bg='#2c3e50')
        title_label.pack(expand=True)
        
        # Main content frame
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Left panel - Input
        left_panel = tk.Frame(main_frame, bg='#ecf0f1', width=400)
        left_panel.pack(side='left', fill='y', padx=(0, 5))
        left_panel.pack_propagate(False)
        
        # Right panel - Results
        right_panel = tk.Frame(main_frame, bg='#ecf0f1')
        right_panel.pack(side='right', fill='both', expand=True, padx=(5, 0))
        
        # Create left panel content
        self.create_input_panel(left_panel)
        
        # Create right panel content
        self.create_results_panel(right_panel)
    
    def create_input_panel(self, parent):
        """Create the input panel with feature entry fields."""
        # Model info frame
        model_frame = tk.LabelFrame(parent, text="Model Information", 
                                   font=('Arial', 10, 'bold'), bg='#ecf0f1')
        model_frame.pack(fill='x', padx=10, pady=5)
        
        self.model_label = tk.Label(model_frame, text=f"Model: {self.model_name}", 
                                   bg='#ecf0f1', font=('Arial', 9))
        self.model_label.pack(pady=5)
        
        load_btn = tk.Button(model_frame, text="Load Model", 
                            command=self.load_model, bg='#3498db', fg='white')
        load_btn.pack(pady=5)
        
        # Feature input frame
        input_frame = tk.LabelFrame(parent, text="Galaxy Features", 
                                   font=('Arial', 10, 'bold'), bg='#ecf0f1')
        input_frame.pack(fill='x', padx=10, pady=5)
        
        # Create feature entry fields
        feature_descriptions = {
            'redshift': 'Redshift (0.01-0.3): Distance measure',
            'magnitude': 'Magnitude (15-25): Brightness',
            'size': 'Size (0.5-10): Angular size',
            'color_index': 'Color Index (-0.5-2.0): B-V color',
            'concentration': 'Concentration (0.1-0.9): Light concentration',
            'asymmetry': 'Asymmetry (0.0-1.0): Symmetry measure',
            'smoothness': 'Smoothness (0.0-1.0): Surface smoothness'
        }
        
        for i, feature in enumerate(self.feature_names):
            # Feature label
            label = tk.Label(input_frame, text=feature_descriptions[feature], 
                           bg='#ecf0f1', font=('Arial', 8), wraplength=300)
            label.pack(anchor='w', pady=(5, 0))
            
            # Entry field
            entry = tk.Entry(input_frame, width=20, font=('Arial', 9))
            entry.pack(anchor='w', pady=(0, 5))
            self.feature_entries[feature] = entry
        
        # Buttons frame
        button_frame = tk.Frame(input_frame, bg='#ecf0f1')
        button_frame.pack(fill='x', pady=10)
        
        predict_btn = tk.Button(button_frame, text="🔮 Predict Galaxy Type", 
                               command=self.predict_single, bg='#e74c3c', fg='white',
                               font=('Arial', 10, 'bold'))
        predict_btn.pack(side='left', padx=(0, 5))
        
        clear_btn = tk.Button(button_frame, text="Clear", 
                             command=self.clear_inputs, bg='#95a5a6', fg='white')
        clear_btn.pack(side='left')
        
        # Batch prediction frame
        batch_frame = tk.LabelFrame(parent, text="Batch Prediction", 
                                   font=('Arial', 10, 'bold'), bg='#ecf0f1')
        batch_frame.pack(fill='x', padx=10, pady=5)
        
        upload_btn = tk.Button(batch_frame, text="📁 Upload CSV File", 
                              command=self.upload_csv, bg='#9b59b6', fg='white')
        upload_btn.pack(pady=5)
        
        # Educational info frame
        info_frame = tk.LabelFrame(parent, text="About Galaxy Types", 
                                  font=('Arial', 10, 'bold'), bg='#ecf0f1')
        info_frame.pack(fill='x', padx=10, pady=5)
        
        info_text = """🌌 Spiral Galaxies:
• Have beautiful spiral arms
• Like our Milky Way
• Often blue due to young stars

🔴 Elliptical Galaxies:
• Round or oval shaped
• Often red due to old stars
• No spiral structure

🌟 Irregular Galaxies:
• Don't fit neat categories
• Often chaotic shapes
• May be merging galaxies"""
        
        info_label = tk.Label(info_frame, text=info_text, 
                             bg='#ecf0f1', font=('Arial', 8), 
                             justify='left', wraplength=350)
        info_label.pack(pady=5)
    
    def create_results_panel(self, parent):
        """Create the results panel for displaying predictions."""
        # Results frame
        results_frame = tk.LabelFrame(parent, text="Prediction Results", 
                                     font=('Arial', 10, 'bold'), bg='#ecf0f1')
        results_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Text widget for results
        self.results_text = tk.Text(results_frame, height=15, width=50, 
                                   font=('Courier', 10), bg='white')
        scrollbar = tk.Scrollbar(results_frame, orient='vertical', 
                                command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)
        
        self.results_text.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        # Initial message
        self.results_text.insert('1.0', "Welcome to Galaxy Classification AI!\n\n")
        self.results_text.insert('end', "1. Load a trained model\n")
        self.results_text.insert('end', "2. Enter galaxy features or upload a CSV file\n")
        self.results_text.insert('end', "3. Click 'Predict Galaxy Type' to see results\n\n")
        self.results_text.insert('end', "Ready to classify some galaxies! 🌌\n")
        
        # Matplotlib frame for plots
        self.plot_frame = tk.Frame(results_frame, bg='#ecf0f1')
        self.plot_frame.pack(fill='both', expand=True, pady=(10, 0))
    
    def auto_load_model(self):
        """Try to automatically load a model if one exists."""
        model_path = "data/best_galaxy_model.pkl"
        if os.path.exists(model_path):
            try:
                self.model = joblib.load(model_path)
                self.model_name = "Best Galaxy Model"
                self.update_model_label()
                self.log_message("✅ Model loaded automatically!")
            except Exception as e:
                self.log_message(f"❌ Error loading model: {e}")
    
    def load_model(self):
        """Load a trained model from file."""
        file_path = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[("Pickle files", "*.pkl"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                self.model = joblib.load(file_path)
                self.model_name = os.path.basename(file_path)
                self.update_model_label()
                self.log_message(f"✅ Model loaded: {self.model_name}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load model: {e}")
    
    def update_model_label(self):
        """Update the model label display."""
        self.model_label.config(text=f"Model: {self.model_name}")
    
    def predict_single(self):
        """Predict galaxy type for manually entered features."""
        if self.model is None:
            messagebox.showwarning("Warning", "Please load a model first!")
            return
        
        try:
            # Get feature values
            features = []
            for feature in self.feature_names:
                value = self.feature_entries[feature].get().strip()
                if not value:
                    messagebox.showerror("Error", f"Please enter a value for {feature}")
                    return
                features.append(float(value))
            
            # Make prediction
            features_array = np.array(features).reshape(1, -1)
            prediction = self.model.predict(features_array)[0]
            
            # Get confidence if available
            confidence = None
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(features_array)[0]
                confidence = np.max(probabilities)
            
            # Display results
            self.log_message("\n" + "="*50)
            self.log_message("🔮 SINGLE GALAXY PREDICTION")
            self.log_message("="*50)
            self.log_message(f"Input Features:")
            for feature, value in zip(self.feature_names, features):
                self.log_message(f"  {feature}: {value}")
            self.log_message(f"\nPredicted Galaxy Type: {prediction}")
            if confidence is not None:
                self.log_message(f"Confidence: {confidence:.2f}")
            self.log_message("="*50)
            
        except ValueError as e:
            messagebox.showerror("Error", f"Invalid input: {e}")
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {e}")
    
    def upload_csv(self):
        """Upload and process a CSV file for batch prediction."""
        if self.model is None:
            messagebox.showwarning("Warning", "Please load a model first!")
            return
        
        file_path = filedialog.askopenfilename(
            title="Select CSV File",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                # Load CSV
                df = pd.read_csv(file_path)
                self.log_message(f"\n📁 Loaded CSV file: {os.path.basename(file_path)}")
                self.log_message(f"Rows: {len(df)}, Columns: {len(df.columns)}")
                
                # Check if required features are present
                missing_features = [f for f in self.feature_names if f not in df.columns]
                if missing_features:
                    self.log_message(f"❌ Missing features: {missing_features}")
                    return
                
                # Make predictions
                X = df[self.feature_names].values
                predictions = self.model.predict(X)
                
                # Get confidence if available
                if hasattr(self.model, 'predict_proba'):
                    probabilities = self.model.predict_proba(X)
                    confidences = np.max(probabilities, axis=1)
                else:
                    confidences = [None] * len(predictions)
                
                # Display results
                self.log_message("\n" + "="*50)
                self.log_message("📊 BATCH PREDICTION RESULTS")
                self.log_message("="*50)
                
                # Count predictions
                unique, counts = np.unique(predictions, return_counts=True)
                for galaxy_type, count in zip(unique, counts):
                    self.log_message(f"{galaxy_type}: {count} galaxies")
                
                # Show first few predictions
                self.log_message(f"\nFirst 10 predictions:")
                for i in range(min(10, len(predictions))):
                    conf_str = f" (conf: {confidences[i]:.2f})" if confidences[i] is not None else ""
                    self.log_message(f"  Galaxy {i+1}: {predictions[i]}{conf_str}")
                
                if len(predictions) > 10:
                    self.log_message(f"  ... and {len(predictions)-10} more")
                
                self.log_message("="*50)
                
                # Save results
                results_df = df.copy()
                results_df['predicted_type'] = predictions
                if confidences[0] is not None:
                    results_df['confidence'] = confidences
                
                output_path = file_path.replace('.csv', '_predictions.csv')
                results_df.to_csv(output_path, index=False)
                self.log_message(f"💾 Results saved to: {os.path.basename(output_path)}")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to process CSV: {e}")
    
    def clear_inputs(self):
        """Clear all input fields."""
        for entry in self.feature_entries.values():
            entry.delete(0, tk.END)
        self.log_message("🧹 Input fields cleared")
    
    def log_message(self, message):
        """Add a message to the results text widget."""
        self.results_text.insert('end', message + '\n')
        self.results_text.see('end')
        self.root.update()

def main():
    """Main function to run the GUI."""
    print("Starting Galaxy Classification GUI...")
    
    # Create the main window
    root = tk.Tk()
    
    # Create the application
    app = GalaxyClassificationGUI(root)
    
    # Start the GUI
    root.mainloop()

if __name__ == "__main__":
    main()
