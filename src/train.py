"""
Galaxy Classification Training Script

This script trains machine learning models to classify galaxies.

"""

import os
import sys
import numpy
import numpy as np
from data_loader import GalaxyDataLoader, ensure_data_dir
from model import GalaxyClassifier

# Optional imports for visualization
try:
    import matplotlib.pyplot as plt  # type: ignore
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False
    print("Note: matplotlib not available. Visualization features disabled.")

def main():
    """
    Main training function that orchestrates the entire training process.
    """
    print("=" * 60)
    print("🌌 GALAXY CLASSIFICATION AI TRAINING 🌌")
    print("=" * 60)
    print("This script will train AI models to classify galaxies!")
    print("Perfect for learning about machine learning and astronomy.")
    print("=" * 60)
    
    # Step 1: Load and explore data
    print("\n📊 STEP 1: LOADING GALAXY DATA")
    print("-" * 40)
    
    loader = GalaxyDataLoader()
    
    # Try to load real data, fall back to sample data
    data_file = "data/galaxy_data.csv"
    if os.path.exists(data_file):
        print(f"Found data file: {data_file}")
        data = loader.load_data(data_file)
    else:
        print("No data file found. Creating sample data for demonstration...")
        data = loader.load_data()
    
    # Explore the data
    loader.explore_data()
    
    # Step 2: Prepare data for machine learning
    print("\n🔧 STEP 2: PREPARING DATA FOR MACHINE LEARNING")
    print("-" * 40)
    
    X_train, X_test, y_train, y_test = loader.prepare_data()
    
    if X_train is None:
        print("❌ Error: Could not prepare data. Exiting.")
        return
    
    # Step 3: Train the models
    print("\n🤖 STEP 3: TRAINING MACHINE LEARNING MODELS")
    print("-" * 40)
    
    classifier = GalaxyClassifier()
    
    # Train all models
    results = classifier.train_models(
        X_train, y_train, X_test, y_test, 
        loader.get_feature_names()
    )
    
    # Step 4: Cross-validation
    print("\n📈 STEP 4: CROSS-VALIDATION")
    print("-" * 40)
    
    # Combine all data for cross-validation
    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])
    
    cv_results = classifier.cross_validate(X_all, y_all, cv=5)
    
    # Step 5: Save the best model
    print("\n💾 STEP 5: SAVING THE BEST MODEL")
    print("-" * 40)
    
    model_path = "data/best_galaxy_model.pkl"
    classifier.save_model(model_path)
    
    # Step 6: Show summary
    print("\n📋 TRAINING SUMMARY")
    print("-" * 40)
    print(f"Total galaxies processed: {len(data)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Best model: {classifier.best_model_name}")
    print(f"Best accuracy: {results[classifier.best_model_name]:.3f}")
    print(f"Model saved to: {model_path}")
    
    # Step 7: Demo predictions
    print("\n🔮 STEP 7: DEMO PREDICTIONS")
    print("-" * 40)
    
    demo_predictions(X_test[:5], y_test[:5], classifier)
    
    print("\n🎉 TRAINING COMPLETE!")
    print("=" * 60)
    print("Your galaxy classification AI is ready!")
    print("You can now use it to classify new galaxies.")
    print("Run 'python src/gui.py' to try the interactive interface!")
    print("=" * 60)

def demo_predictions(X_sample, y_sample, classifier):
    """
    Show some example predictions to demonstrate the model.
    """
    print("Here are some example predictions:")
    print("-" * 30)
    
    for i, (features, true_label) in enumerate(zip(X_sample, y_sample)):
        prediction, confidence = classifier.predict(features)
        
        print(f"Galaxy {i+1}:")
        print(f"  True type: {true_label}")
        print(f"  Predicted: {prediction}")
        if confidence is not None:
            print(f"  Confidence: {confidence:.2f}")
        print(f"  Correct: {'✅' if prediction == true_label else '❌'}")
        print()

def create_sample_galaxy_data():
    """
    Create a sample CSV file with galaxy data for demonstration.
    This simulates what real Galaxy Zoo data might look like.
    """
    print("Creating sample galaxy data file...")
    
    # Create sample data
    loader = GalaxyDataLoader()
    data = loader.create_sample_data()
    
    # Save to CSV
    ensure_data_dir()
    data_file = "data/galaxy_data.csv"
    data.to_csv(data_file, index=False)
    print(f"Sample data saved to: {data_file}")
    
    return data_file

if __name__ == "__main__":
    # Check if we need to create sample data
    if not os.path.exists("data/galaxy_data.csv"):
        print("No galaxy data found. Creating sample data...")
        create_sample_galaxy_data()
    
    # Run the main training process
    main()

