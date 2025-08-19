"""
Model Evaluation Module
======================

Comprehensive evaluation of the menstrual disturbance prediction model.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, List, Tuple
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, 
    precision_score, recall_score, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, accuracy_score
)
import json
from datetime import datetime

logger = logging.getLogger(__name__)

class MenstrualModelEvaluator:
    """Evaluates performance of menstrual disturbance prediction model."""
    
    def __init__(self, model, feature_names: List[str] = None):
        """Initialize model evaluator.
        
        Args:
            model: Trained model
            feature_names: List of feature names
        """
        self.model = model
        self.feature_names = feature_names or []
        self.evaluation_results = {}
        self.predictions = {}
        
    def evaluate_model(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """Comprehensive model evaluation.
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary with evaluation results
        """
        logger.info("📊 Evaluating model performance...")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Store predictions
        self.predictions = {
            'y_true': y_test.tolist(),
            'y_pred': y_pred.tolist(),
            'y_pred_proba': y_pred_proba.tolist()
        }
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Get feature importance
        feature_importance = self._get_feature_importance()
        
        # Create comprehensive results
        self.evaluation_results = {
            'metrics': metrics,
            'feature_importance': feature_importance,
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'evaluation_date': datetime.now().isoformat(),
            'test_samples': len(y_test),
            'feature_count': len(self.feature_names)
        }
        
        # Log results
        self._log_results(metrics)
        
        return self.evaluation_results
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray, y_pred_proba: np.ndarray) -> Dict[str, float]:
        """Calculate evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            
        Returns:
            Dictionary with metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'roc_auc': roc_auc_score(y_true, y_pred_proba),
            'average_precision': average_precision_score(y_true, y_pred_proba)
        }
        
        # Calculate specificity manually
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        metrics['negative_predictive_value'] = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        
        return metrics
    
    def _get_feature_importance(self) -> List[Dict[str, Any]]:
        """Get feature importance from model.
        
        Returns:
            List of feature importance dictionaries
        """
        if not hasattr(self.model, 'feature_importances_'):
            return []
        
        importance_data = []
        for feature, importance in zip(self.feature_names, self.model.feature_importances_):
            importance_data.append({
                'feature': feature,
                'importance': float(importance)
            })
        
        # Sort by importance
        importance_data.sort(key=lambda x: x['importance'], reverse=True)
        
        return importance_data
    
    def _log_results(self, metrics: Dict[str, float]):
        """Log evaluation results.
        
        Args:
            metrics: Dictionary of metrics
        """
        logger.info("📊 Model Performance Metrics:")
        for metric, value in metrics.items():
            logger.info(f"   {metric.replace('_', ' ').title()}: {value:.3f}")
        
        # Clinical interpretation
        logger.info("\n🏥 Clinical Interpretation:")
        sensitivity = metrics['recall']
        specificity = metrics['specificity']
        ppv = metrics['precision']
        npv = metrics['negative_predictive_value']
        
        logger.info(f"   Sensitivity (Recall): {sensitivity:.1%} - Identifies {sensitivity:.1%} of women with menstrual issues")
        logger.info(f"   Specificity: {specificity:.1%} - Correctly identifies {specificity:.1%} of women without issues")
        logger.info(f"   Positive Predictive Value: {ppv:.1%} - {ppv:.1%} of high-risk predictions are accurate")
        logger.info(f"   Negative Predictive Value: {npv:.1%} - {npv:.1%} reliable when predicting low risk")
    
    def get_top_features(self, n: int = 10) -> List[Dict[str, Any]]:
        """Get top N most important features.
        
        Args:
            n: Number of top features to return
            
        Returns:
            List of top feature dictionaries
        """
        if 'feature_importance' not in self.evaluation_results:
            return []
        
        return self.evaluation_results['feature_importance'][:n]
    
    def get_drug_category_importance(self) -> List[Dict[str, Any]]:
        """Get importance of drug category features.
        
        Returns:
            List of drug category feature importance
        """
        if 'feature_importance' not in self.evaluation_results:
            return []
        
        # Filter for drug category features (correlation-based categories)
        drug_categories = [
            'NonMenstrual_Exclusive', 'NonMenstrual_Dominant', 'NonMenstrual_Strong',
            'NonMenstrual_Moderate', 'NonMenstrual_Slight', 'Neutral_Low',
            'Neutral_High', 'Menstrual_Slight', 'Menstrual_Strong', 'Menstrual_Dominant'
        ]
        
        drug_importance = []
        for feature_data in self.evaluation_results['feature_importance']:
            if any(category in feature_data['feature'] for category in drug_categories):
                drug_importance.append(feature_data)
        
        return drug_importance
    
    def get_correlation_insights(self) -> Dict[str, Any]:
        """Get insights about correlation-based categorization.
        
        Returns:
            Dictionary with correlation insights
        """
        drug_importance = self.get_drug_category_importance()
        
        if not drug_importance:
            return {}
        
        # Analyze patterns
        menstrual_related_importance = sum(
            item['importance'] for item in drug_importance 
            if any(keyword in item['feature'] for keyword in ['Menstrual_', 'Neutral_'])
        )
        
        non_menstrual_importance = sum(
            item['importance'] for item in drug_importance 
            if 'NonMenstrual_' in item['feature']
        )
        
        insights = {
            'total_drug_category_importance': sum(item['importance'] for item in drug_importance),
            'menstrual_related_importance': menstrual_related_importance,
            'non_menstrual_importance': non_menstrual_importance,
            'top_drug_category': drug_importance[0] if drug_importance else None,
            'drug_categories_in_top_10': len([
                item for item in self.get_top_features(10) 
                if any(cat in item['feature'] for cat in [
                    'NonMenstrual_', 'Menstrual_', 'Neutral_'
                ])
            ])
        }
        
        return insights
    
    def generate_clinical_report(self) -> str:
        """Generate a clinical interpretation report.
        
        Returns:
            Clinical report as string
        """
        if not self.evaluation_results:
            return "No evaluation results available."
        
        metrics = self.evaluation_results['metrics']
        top_features = self.get_top_features(5)
        drug_insights = self.get_correlation_insights()
        
        report = f"""
MENSTRUAL DISTURBANCE PREDICTION MODEL - CLINICAL EVALUATION REPORT
================================================================

Model Performance Summary:
• Overall Accuracy: {metrics['accuracy']:.1%}
• Sensitivity (Recall): {metrics['recall']:.1%}
• Specificity: {metrics['specificity']:.1%}
• Positive Predictive Value: {metrics['precision']:.1%}
• Negative Predictive Value: {metrics['negative_predictive_value']:.1%}
• ROC AUC: {metrics['roc_auc']:.3f}

Clinical Interpretation:
• The model successfully identifies {metrics['recall']:.1%} of women who will experience menstrual disturbances
• When predicting low risk, the model is {metrics['negative_predictive_value']:.1%} reliable
• {metrics['precision']:.1%} of high-risk predictions are accurate, requiring clinical judgment for confirmation

Key Risk Factors Identified:
"""
        
        for i, feature in enumerate(top_features, 1):
            report += f"  {i}. {feature['feature']} (Importance: {feature['importance']:.3f})\n"
        
        if drug_insights:
            report += f"""
Correlation-Based Drug Analysis:
• Drug categories contribute {drug_insights['total_drug_category_importance']:.1%} to model decisions
• {drug_insights['drug_categories_in_top_10']} drug categories appear in top 10 features
• Top drug risk factor: {drug_insights['top_drug_category']['feature'] if drug_insights['top_drug_category'] else 'N/A'}

Clinical Recommendations:
• Focus monitoring on patients with identified high-risk drug patterns
• Use model predictions as decision support, not replacement for clinical judgment
• Consider menstrual history when prescribing medications in top risk categories
"""
        
        return report
    
    def save_evaluation_results(self, output_path: str):
        """Save evaluation results to file.
        
        Args:
            output_path: Path to save results
        """
        from pathlib import Path
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save comprehensive results
        results_to_save = {
            'evaluation_results': self.evaluation_results,
            'predictions': self.predictions,
            'correlation_insights': self.get_correlation_insights(),
            'clinical_report': self.generate_clinical_report()
        }
        
        with open(output_path, 'w') as f:
            json.dump(results_to_save, f, indent=2, default=str)
        
        logger.info(f"💾 Evaluation results saved to {output_path}")


def evaluate_menstrual_model(model, X_test: pd.DataFrame, y_test: pd.Series, 
                            feature_names: List[str] = None) -> Tuple[Dict[str, Any], MenstrualModelEvaluator]:
    """Convenience function to evaluate menstrual model.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        feature_names: List of feature names
        
    Returns:
        Tuple of (evaluation_results, evaluator_instance)
    """
    evaluator = MenstrualModelEvaluator(model, feature_names)
    results = evaluator.evaluate_model(X_test, y_test)
    
    return results, evaluator