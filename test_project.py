#!/usr/bin/env python3
"""
Galaxy Classification AI - Test Suite

Comprehensive tests for all project components.
"""

import sys
import os

# Add src to path
sys.path.append('src')

def test_imports():
    """Test that all required packages can be imported."""
    print("=" * 60)
    print("🧪 TESTING IMPORTS")
    print("=" * 60)
    
    errors = []
    
    # Test core packages
    try:
        import numpy
        print("✓ NumPy imported")
    except ImportError as e:
        errors.append(f"NumPy: {e}")
        print(f"✗ NumPy import failed: {e}")
    
    try:
        import pandas
        print("✓ Pandas imported")
    except ImportError as e:
        errors.append(f"Pandas: {e}")
        print(f"✗ Pandas import failed: {e}")
    
    try:
        import sklearn
        print("✓ Scikit-learn imported")
    except ImportError as e:
        errors.append(f"Scikit-learn: {e}")
        print(f"✗ Scikit-learn import failed: {e}")
    
    # Test project modules
    try:
        from data_loader import GalaxyDataLoader
        print("✓ GalaxyDataLoader imported")
    except ImportError as e:
        errors.append(f"GalaxyDataLoader: {e}")
        print(f"✗ GalaxyDataLoader import failed: {e}")
    
    try:
        from model import GalaxyClassifier
        print("✓ GalaxyClassifier imported")
    except ImportError as e:
        errors.append(f"GalaxyClassifier: {e}")
        print(f"✗ GalaxyClassifier import failed: {e}")
    
    try:
        from evaluate import GalaxyModelEvaluator
        print("✓ GalaxyModelEvaluator imported")
    except ImportError as e:
        print(f"⚠ GalaxyModelEvaluator import failed (optional): {e}")
    
    if errors:
        print(f"\n❌ {len(errors)} import error(s) found!")
        return False
    else:
        print("\n✅ All imports successful!")
        return True

def test_data_loading():
    """Test data loading functionality."""
    print("\n" + "=" * 60)
    print("🧪 TESTING DATA LOADING")
    print("=" * 60)
    
    try:
        from data_loader import GalaxyDataLoader
        
        loader = GalaxyDataLoader()
        print("✓ GalaxyDataLoader created")
        
        data = loader.create_sample_data()
        print(f"✓ Sample data created: {len(data)} galaxies")
        
        if 'galaxy_type' in data.columns:
            print(f"✓ Galaxy types: {data['galaxy_type'].value_counts().to_dict()}")
        else:
            print("⚠ No 'galaxy_type' column found")
        
        return True
    except Exception as e:
        print(f"✗ Data loading failed: {e}")
        return False

def test_data_preparation():
    """Test data preparation functionality."""
    print("\n" + "=" * 60)
    print("🧪 TESTING DATA PREPARATION")
    print("=" * 60)
    
    try:
        from data_loader import GalaxyDataLoader
        
        loader = GalaxyDataLoader()
        data = loader.create_sample_data()
        
        X_train, X_test, y_train, y_test = loader.prepare_data()
        
        if X_train is None:
            print("✗ Data preparation returned None")
            return False
        
        print(f"✓ Training set: {X_train.shape[0]} samples")
        print(f"✓ Test set: {X_test.shape[0]} samples")
        print(f"✓ Features: {X_train.shape[1]}")
        
        return True
    except Exception as e:
        print(f"✗ Data preparation failed: {e}")
        return False

def test_model_training():
    """Test model training functionality."""
    print("\n" + "=" * 60)
    print("🧪 TESTING MODEL TRAINING")
    print("=" * 60)
    
    try:
        from data_loader import GalaxyDataLoader
        from model import GalaxyClassifier
        
        loader = GalaxyDataLoader()
        data = loader.create_sample_data()
        X_train, X_test, y_train, y_test = loader.prepare_data()
        
        if X_train is None:
            print("✗ Cannot test training - data preparation failed")
            return False
        
        classifier = GalaxyClassifier()
        print("✓ GalaxyClassifier created")
        
        results = classifier.train_models(
            X_train, y_train, X_test, y_test,
            loader.get_feature_names()
        )
        
        print(f"✓ Models trained successfully")
        print(f"✓ Best model: {classifier.best_model_name}")
        print(f"✓ Best accuracy: {results[classifier.best_model_name]:.3f}")
        
        return True
    except Exception as e:
        print(f"✗ Model training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_predictions():
    """Test prediction functionality."""
    print("\n" + "=" * 60)
    print("🧪 TESTING PREDICTIONS")
    print("=" * 60)
    
    try:
        from data_loader import GalaxyDataLoader
        from model import GalaxyClassifier
        
        loader = GalaxyDataLoader()
        data = loader.create_sample_data()
        X_train, X_test, y_train, y_test = loader.prepare_data()
        
        if X_train is None:
            print("✗ Cannot test predictions - data preparation failed")
            return False
        
        classifier = GalaxyClassifier()
        classifier.train_models(
            X_train, y_train, X_test, y_test,
            loader.get_feature_names()
        )
        
        # Test single prediction
        test_sample = X_test[0]
        prediction, confidence = classifier.predict(test_sample)
        
        print(f"✓ Prediction made: {prediction}")
        if confidence is not None:
            print(f"✓ Confidence: {confidence:.3f}")
        
        return True
    except Exception as e:
        print(f"✗ Prediction test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🌌" * 20)
    print("🌌 GALAXY CLASSIFICATION AI - TEST SUITE 🌌")
    print("🌌" * 20)
    
    results = []
    
    # Run all tests
    results.append(("Imports", test_imports()))
    results.append(("Data Loading", test_data_loading()))
    results.append(("Data Preparation", test_data_preparation()))
    results.append(("Model Training", test_model_training()))
    results.append(("Predictions", test_predictions()))
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    print("\n" + "=" * 60)
    if passed == total:
        print(f"🎉 ALL TESTS PASSED! ({passed}/{total})")
        print("=" * 60)
        return 0
    else:
        print(f"⚠️  SOME TESTS FAILED ({passed}/{total} passed)")
        print("=" * 60)
        return 1

if __name__ == "__main__":
    sys.exit(main())

