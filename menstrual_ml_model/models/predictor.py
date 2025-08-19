"""
Model Prediction Module
======================

Handles prediction and inference for the menstrual disturbance model.
Production-ready prediction interface for RAG integration.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, List, Optional
import joblib
import json
from pathlib import Path

logger = logging.getLogger(__name__)

class MenstrualRiskPredictor:
    """Production predictor for menstrual disturbance risk assessment."""
    
    def __init__(self, model_path: str, features_path: str, categories_path: str):
        """Initialize predictor with model files.
        
        Args:
            model_path: Path to trained model file
            features_path: Path to feature names file
            categories_path: Path to drug categories file
        """
        self.model_path = Path(model_path)
        self.features_path = Path(features_path)
        self.categories_path = Path(categories_path)
        
        self.model = None
        self.feature_names = []
        self.drug_categories = {}
        
        self._load_model_components()
    
    def _load_model_components(self):
        """Load all model components."""
        logger.info("Loading model components...")
        
        # Load trained model
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        self.model = joblib.load(self.model_path)
        logger.info(f"✅ Model loaded from {self.model_path}")
        
        # Load feature names
        if not self.features_path.exists():
            raise FileNotFoundError(f"Features file not found: {self.features_path}")
        
        self.feature_names = joblib.load(self.features_path)
        logger.info(f"✅ Feature names loaded: {len(self.feature_names)} features")
        
        # Load drug categories
        if not self.categories_path.exists():
            raise FileNotFoundError(f"Categories file not found: {self.categories_path}")
        
        with open(self.categories_path, 'r') as f:
            self.drug_categories = json.load(f)
        logger.info(f"✅ Drug categories loaded: {len(self.drug_categories)} categories")
    
    def predict_menstrual_risk(self, patient_drugs: List[str], 
                              patient_age: Optional[float] = None,
                              patient_weight: Optional[float] = None, 
                              patient_sex: str = 'F') -> Dict[str, Any]:
        """Predict menstrual disturbance risk for a patient.
        
        Args:
            patient_drugs: List of drug names
            patient_age: Patient age (optional)
            patient_weight: Patient weight (optional)
            patient_sex: Patient sex ('F' or 'M')
            
        Returns:
            Dictionary with prediction results and explanations
        """
        logger.info(f"Predicting menstrual risk for patient with {len(patient_drugs)} drugs")
        
        # Create feature vector
        features = self._create_feature_vector(
            patient_drugs, patient_age, patient_weight, patient_sex
        )
        
        # Make prediction
        risk_probability = self.model.predict_proba([features])[0][1]
        risk_prediction = self.model.predict([features])[0]
        
        # Analyze drug risk factors
        drug_analysis = self._analyze_drug_risks(patient_drugs)
        
        # Determine risk level and recommendation
        risk_level, recommendation = self._interpret_risk(risk_probability, drug_analysis)
        
        # Create comprehensive result
        result = {
            'risk_probability': float(risk_probability),
            'risk_level': risk_level,
            'prediction': int(risk_prediction),
            'recommendation': recommendation,
            'drug_analysis': drug_analysis,
            'patient_info': {
                'total_drugs': len(patient_drugs),
                'age': patient_age,
                'weight': patient_weight,
                'sex': patient_sex
            },
            'explanation': self._generate_explanation(risk_probability, risk_level, drug_analysis)
        }
        
        logger.info(f"Prediction complete: {risk_level} risk ({risk_probability:.1%})")
        
        return result
    
    def _create_feature_vector(self, patient_drugs: List[str], 
                              patient_age: Optional[float],
                              patient_weight: Optional[float], 
                              patient_sex: str) -> np.ndarray:
        """Create feature vector for prediction.
        
        Args:
            patient_drugs: List of drug names
            patient_age: Patient age
            patient_weight: Patient weight
            patient_sex: Patient sex
            
        Returns:
            Feature vector as numpy array
        """
        features = np.zeros(len(self.feature_names))
        feature_dict = {name: i for i, name in enumerate(self.feature_names)}
        
        # Fill demographic features
        if patient_age is not None and 'age' in feature_dict:
            features[feature_dict['age']] = patient_age
        
        if patient_weight is not None and 'wt' in feature_dict:
            features[feature_dict['wt']] = patient_weight
        
        # Handle sex encoding
        if 'sex_F' in feature_dict:
            features[feature_dict['sex_F']] = 1 if patient_sex == 'F' else 0
        if 'sex_M' in feature_dict:
            features[feature_dict['sex_M']] = 1 if patient_sex == 'M' else 0
        
        # Fill drug category features
        patient_drugs_upper = [drug.upper() for drug in patient_drugs]
        
        for category, category_drugs in self.drug_categories.items():
            count = 0
            for patient_drug in patient_drugs_upper:
                for category_drug in category_drugs:
                    if category_drug.upper() in patient_drug or patient_drug in category_drug.upper():
                        count += 1
                        break
            
            if category in feature_dict:
                features[feature_dict[category]] = min(count, 5)  # Cap at 5
        
        return features
    
    def _analyze_drug_risks(self, patient_drugs: List[str]) -> Dict[str, Any]:
        """Analyze which drugs contribute to risk.
        
        Args:
            patient_drugs: List of drug names
            
        Returns:
            Dictionary with drug risk analysis
        """
        patient_drugs_upper = [drug.upper() for drug in patient_drugs]
        risk_analysis = {
            'high_risk_drugs': [],
            'moderate_risk_drugs': [],
            'low_risk_drugs': [],
            'category_matches': {}
        }
        
        # Risk levels based on correlation categories
        high_risk_categories = ['Menstrual_Dominant', 'Menstrual_Strong']
        moderate_risk_categories = ['Menstrual_Slight', 'Neutral_High', 'Neutral_Low']
        low_risk_categories = ['NonMenstrual_Slight', 'NonMenstrual_Moderate']
        
        for category, category_drugs in self.drug_categories.items():
            matched_drugs = []
            
            for patient_drug in patient_drugs_upper:
                for category_drug in category_drugs:
                    if category_drug.upper() in patient_drug or patient_drug in category_drug.upper():
                        matched_drugs.append(patient_drug)
                        break
            
            if matched_drugs:
                risk_analysis['category_matches'][category] = matched_drugs
                
                # Categorize risk level
                if category in high_risk_categories:
                    risk_analysis['high_risk_drugs'].extend(matched_drugs)
                elif category in moderate_risk_categories:
                    risk_analysis['moderate_risk_drugs'].extend(matched_drugs)
                elif category in low_risk_categories:
                    risk_analysis['low_risk_drugs'].extend(matched_drugs)
        
        # Remove duplicates
        risk_analysis['high_risk_drugs'] = list(set(risk_analysis['high_risk_drugs']))
        risk_analysis['moderate_risk_drugs'] = list(set(risk_analysis['moderate_risk_drugs']))
        risk_analysis['low_risk_drugs'] = list(set(risk_analysis['low_risk_drugs']))
        
        return risk_analysis
    
    def _interpret_risk(self, risk_probability: float, 
                       drug_analysis: Dict[str, Any]) -> tuple[str, str]:
        """Interpret risk level and generate recommendation.
        
        Args:
            risk_probability: Predicted risk probability
            drug_analysis: Drug risk analysis
            
        Returns:
            Tuple of (risk_level, recommendation)
        """
        if risk_probability > 0.7:
            risk_level = "HIGH"
            recommendation = ("High risk of menstrual disturbances detected. "
                            "Consult healthcare provider immediately to discuss "
                            "current medications and menstrual health monitoring.")
        elif risk_probability > 0.4:
            risk_level = "MODERATE"
            recommendation = ("Moderate risk identified. Monitor menstrual patterns "
                            "closely and discuss any changes with healthcare provider. "
                            "Consider scheduling a follow-up appointment.")
        elif risk_probability > 0.2:
            risk_level = "LOW"
            recommendation = ("Low risk detected, but continue monitoring. "
                            "Track menstrual patterns and report any significant "
                            "changes to healthcare provider.")
        else:
            risk_level = "VERY LOW"
            recommendation = ("Very low risk of menstrual disturbances. "
                            "Continue regular health monitoring and report "
                            "any unusual changes to healthcare provider.")
        
        # Modify recommendation based on drug analysis
        if drug_analysis['high_risk_drugs']:
            recommendation += f" Note: High-risk medications identified: {', '.join(drug_analysis['high_risk_drugs'][:3])}."
        
        return risk_level, recommendation
    
    def _generate_explanation(self, risk_probability: float, risk_level: str, 
                            drug_analysis: Dict[str, Any]) -> str:
        """Generate human-readable explanation.
        
        Args:
            risk_probability: Risk probability
            risk_level: Risk level
            drug_analysis: Drug analysis
            
        Returns:
            Explanation string
        """
        explanation = f"Based on medication analysis, predicted {risk_level.lower()} risk ({risk_probability:.1%}) of menstrual disturbances."
        
        total_categorized = (len(drug_analysis['high_risk_drugs']) + 
                           len(drug_analysis['moderate_risk_drugs']) + 
                           len(drug_analysis['low_risk_drugs']))
        
        if total_categorized > 0:
            explanation += f" {total_categorized} medications were categorized for risk assessment."
        
        if drug_analysis['high_risk_drugs']:
            explanation += f" High-risk medications include: {', '.join(drug_analysis['high_risk_drugs'][:2])}."
        
        return explanation
    
    def batch_predict(self, patients_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Predict for multiple patients.
        
        Args:
            patients_data: List of patient dictionaries with 'drugs', 'age', 'weight', 'sex'
            
        Returns:
            List of prediction results
        """
        logger.info(f"Batch prediction for {len(patients_data)} patients")
        
        results = []
        for i, patient in enumerate(patients_data):
            if i % 100 == 0 and i > 0:
                logger.info(f"Processed {i}/{len(patients_data)} patients")
            
            result = self.predict_menstrual_risk(
                patient_drugs=patient.get('drugs', []),
                patient_age=patient.get('age'),
                patient_weight=patient.get('weight'),
                patient_sex=patient.get('sex', 'F')
            )
            
            result['patient_id'] = patient.get('id', i)
            results.append(result)
        
        logger.info(f"Batch prediction complete: {len(results)} results")
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about loaded model.
        
        Returns:
            Dictionary with model information
        """
        return {
            'model_type': type(self.model).__name__,
            'feature_count': len(self.feature_names),
            'drug_categories': len(self.drug_categories),
            'model_params': self.model.get_params() if hasattr(self.model, 'get_params') else {},
            'categories_available': list(self.drug_categories.keys())
        }


def load_menstrual_predictor(model_dir: str) -> MenstrualRiskPredictor:
    """Load menstrual risk predictor from directory.
    
    Args:
        model_dir: Directory containing model files
        
    Returns:
        Loaded predictor instance
    """
    model_dir = Path(model_dir)
    
    model_path = model_dir / "menstrual_prediction_model.pkl"
    features_path = model_dir / "menstrual_prediction_model_features.pkl"
    categories_path = model_dir.parent.parent / "models" / "menstrual_correlation_categories.json"
    
    predictor = MenstrualRiskPredictor(model_path, features_path, categories_path)
    
    return predictor