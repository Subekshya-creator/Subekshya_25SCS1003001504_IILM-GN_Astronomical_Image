#!/usr/bin/env python3
"""
Simple Galaxy Classification Demo
"""

import sys
import os
sys.path.append('src')

from data_loader import GalaxyDataLoader
from model import GalaxyClassifier

def main():
    print("🌌" * 20)
    print("🌌 GALAXY CLASSIFICATION AI DEMO 🌌")
    print("🌌" * 20)
    print("Welcome to the complete demonstration!")
    print("This will show you how AI can classify galaxies.")
    print("=" * 50)
    
    # Step 1: Data Loading and Exploration
    print("\n📊 STEP 1: LOADING AND EXPLORING GALAXY DATA")
    print("-" * 50)
    
    loader = GalaxyDataLoader()
    data = loader.load_data()  # Will automatically use existing CSV files
    
    print(f"\n✅ Loaded {len(data)} galaxies!")
    if 'galaxy_type' in data.columns:
        print(f"Galaxy types: {data['galaxy_type'].value_counts().to_dict()}")
    else:
        print("Note: No galaxy_type column found in the data")
    
    # Step 2: Data Preparation
    print("\n🔧 STEP 2: PREPARING DATA FOR MACHINE LEARNING")
    print("-" * 50)
    
    X_train, X_test, y_train, y_test = loader.prepare_data()
    
    print(f"✅ Training set: {X_train.shape[0]} galaxies")
    print(f"✅ Test set: {X_test.shape[0]} galaxies")
    
    # Step 3: Model Training
    print("\n🤖 STEP 3: TRAINING MACHINE LEARNING MODELS")
    print("-" * 50)
    
    classifier = GalaxyClassifier()
    results = classifier.train_models(X_train, y_train, X_test, y_test, 
                                    loader.get_feature_names())
    
    print(f"\n✅ Best model: {classifier.best_model_name}")
    print(f"✅ Best accuracy: {results[classifier.best_model_name]:.3f}")
    
    # Step 4: Demo Predictions
    print("\n🔮 STEP 4: DEMO PREDICTIONS")
    print("-" * 50)
    
    demo_predictions(X_test[:5], y_test[:5], classifier)
    
    # Step 5: Save Model
    print("\n💾 STEP 5: SAVING THE MODEL")
    print("-" * 50)
    
    model_path = "data/best_galaxy_model.pkl"
    classifier.save_model(model_path)
    print(f"✅ Model saved to: {model_path}")
    
    # Final Summary
    print("\n🎉 DEMO COMPLETE!")
    print("=" * 50)
    print("What you've learned:")
    print("✅ How to load and explore galaxy data")
    print("✅ How to prepare data for machine learning")
    print("✅ How to train multiple AI models")
    print("✅ How to evaluate model performance")
    print("✅ How to make predictions on new galaxies")
    print("\nNext steps:")
    print("1. Run 'python src/gui.py' to try the interactive interface")
    print("2. Experiment with different galaxy features")
    print("3. Try training with real Galaxy Zoo data")
    print("4. Learn more about astronomy and machine learning!")
    print("=" * 50)

def demo_predictions(X_sample, y_sample, classifier):
    """Show example predictions."""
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

if __name__ == "__main__":
    main()
