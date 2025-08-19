"""
Model Training Module
====================

Handles training of the menstrual disturbance prediction model using 
correlation-based drug categories.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, Tuple
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib
import json
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

class MenstrualModelTrainer:
    """Trains Random Forest model for menstrual disturbance prediction."""
    
    def __init__(self, model_config: Dict[str, Any] = None):
        """Initialize model trainer.
        
        Args:
            model_config: Model configuration dictionary
        """
        self.model_config = model_config or self._get_default_config()
        self.model = None
        self.training_history = {}
        self.feature_names = []
        
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default model configuration."""
        return {
            'algorithm': 'RandomForestClassifier',
            'hyperparameters': {
                'n_estimators': 200,
                'max_depth': 15,
                'min_samples_split': 20,
                'min_samples_leaf': 10,
                'max_features': 'sqrt',
                'random_state': 42,
                'class_weight': 'balanced',
                'n_jobs': -1
            }
        }
    
    def prepare_data(self, X: pd.DataFrame, y: pd.Series, 
                    test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Prepare data for training.
        
        Args:
            X: Features DataFrame
            y: Target Series
            test_size: Proportion of data for testing
            random_state: Random state for reproducibility
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        logger.info("🔄 Preparing data for training...")
        
        # Store feature names
        self.feature_names = list(X.columns)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state, 
            stratify=y
        )
        
        logger.info(f"   Training set: {X_train.shape[0]:,} samples")
        logger.info(f"   Test set: {X_test.shape[0]:,} samples")
        logger.info(f"   Features: {X_train.shape[1]}")
        
        # Log class distribution
        train_dist = y_train.value_counts()
        test_dist = y_test.value_counts()
        
        logger.info(f"   Training class distribution:")
        for class_val, count in train_dist.items():
            percentage = (count / len(y_train)) * 100
            logger.info(f"     Class {class_val}: {count:,} ({percentage:.1f}%)")
        
        logger.info(f"   Test class distribution:")
        for class_val, count in test_dist.items():
            percentage = (count / len(y_test)) * 100
            logger.info(f"     Class {class_val}: {count:,} ({percentage:.1f}%)")
        
        return X_train, X_test, y_train, y_test
    
    def train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
        """Train the Random Forest model.
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            Trained model
        """
        logger.info("🤖 Training Random Forest model...")
        logger.info(f"   Algorithm: {self.model_config['algorithm']}")
        
        # Log hyperparameters
        logger.info("   Hyperparameters:")
        for param, value in self.model_config['hyperparameters'].items():
            logger.info(f"     {param}: {value}")
        
        # Initialize model
        self.model = RandomForestClassifier(**self.model_config['hyperparameters'])
        
        # Train model
        start_time = datetime.now()
        self.model.fit(X_train, y_train)
        training_time = (datetime.now() - start_time).total_seconds()
        
        logger.info(f"✅ Model training complete!")
        logger.info(f"   Training time: {training_time:.2f} seconds")
        
        # Store training history
        self.training_history = {
            'training_start': start_time.isoformat(),
            'training_duration_seconds': training_time,
            'model_config': self.model_config,
            'training_samples': len(X_train),
            'feature_count': X_train.shape[1],
            'feature_names': list(X_train.columns)
        }
        
        return self.model
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from trained model.
        
        Returns:
            DataFrame with feature importance
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train_model() first.")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logger.info("🔍 Top 10 Most Important Features:")
        for i, (_, row) in enumerate(importance_df.head(10).iterrows(), 1):
            logger.info(f"   {i:2d}. {row['feature']:<30} {row['importance']:.3f}")
        
        return importance_df
    
    def save_model(self, output_dir: str, model_name: str = "menstrual_prediction_model"):
        """Save the trained model and associated files.
        
        Args:
            output_dir: Directory to save model files
            model_name: Base name for model files
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train_model() first.")
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = output_dir / f"{model_name}.pkl"
        joblib.dump(self.model, model_path)
        logger.info(f"✅ Model saved: {model_path}")
        
        # Save feature names
        features_path = output_dir / f"{model_name}_features.pkl"
        joblib.dump(self.feature_names, features_path)
        logger.info(f"✅ Feature names saved: {features_path}")
        
        # Save training history
        history_path = output_dir / f"{model_name}_training_history.json"
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2, default=str)
        logger.info(f"✅ Training history saved: {history_path}")
        
        return {
            'model_path': str(model_path),
            'features_path': str(features_path),
            'history_path': str(history_path)
        }
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get summary of training process.
        
        Returns:
            Dictionary with training summary
        """
        if not self.training_history:
            return {}
        
        summary = {
            'model_type': self.model_config['algorithm'],
            'training_duration': self.training_history.get('training_duration_seconds', 0),
            'training_samples': self.training_history.get('training_samples', 0),
            'feature_count': self.training_history.get('feature_count', 0),
            'hyperparameters': self.model_config['hyperparameters']
        }
        
        if self.model is not None:
            summary['n_estimators_trained'] = self.model.n_estimators
            summary['feature_importances_available'] = True
        
        return summary


def train_menstrual_model(X_train: pd.DataFrame, y_train: pd.Series, 
                         model_config: Dict[str, Any] = None) -> Tuple[RandomForestClassifier, MenstrualModelTrainer]:
    """Convenience function to train menstrual disturbance model.
    
    Args:
        X_train: Training features
        y_train: Training target
        model_config: Model configuration
        
    Returns:
        Tuple of (trained_model, trainer_instance)
    """
    trainer = MenstrualModelTrainer(model_config)
    model = trainer.train_model(X_train, y_train)
    
    return model, trainer