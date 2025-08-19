#!/usr/bin/env python3
"""
Menstrual Risk Predictor for RAG Integration
============================================

Integrates the newly trained correlation-based ML model into the RAG system 
for real-time menstrual disturbance risk assessment.
"""

import os
import sys
import joblib
import pickle
import json
import numpy as np
import pandas as pd
import re
import requests
from typing import List, Dict, Any, Optional, Tuple
import logging
from .rxnorm_drug_mapper import RxNormDrugMapper

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MenstrualRiskPredictor:
    """
    Integrates newly trained correlation-based ML model for menstrual disturbance risk prediction
    """
    
    def __init__(self, models_dir: str = None):
        """Initialize the risk predictor with trained model components"""
        if models_dir is None:
            # Auto-detect path to menstrual_ml_model/outputs/models/menstrual_prediction_model/
            current_dir = os.path.dirname(os.path.abspath(__file__))  # menstrual_ai/core/
            menstrual_ai_dir = os.path.dirname(current_dir)  # menstrual_ai/
            project_dir = os.path.dirname(menstrual_ai_dir)  # project root
            models_dir = os.path.join(project_dir, "menstrual_ml_model", "outputs", "models", "menstrual_prediction_model")
        
        self.models_dir = models_dir
        self.model = None
        self.feature_names = []
        self.drug_categories = {}
        self.metadata = {}
        self.rxnorm_mapper = None
        
        # Load model components
        self._load_model_components()
        
        # Initialize RxNorm mapper for improved drug extraction
        self._initialize_rxnorm_mapper()
    
    def _load_model_components(self):
        """Load all trained model components"""
        try:
            model_name = "menstrual_prediction_model"
            
            # Load model
            model_file = os.path.join(self.models_dir, f"{model_name}.pkl")
            self.model = joblib.load(model_file)
            logger.info(f"Model loaded: {model_file}")
            
            # Load feature names
            features_file = os.path.join(self.models_dir, f"{model_name}_features.pkl")
            with open(features_file, 'rb') as f:
                self.feature_names = pickle.load(f)
            logger.info(f"Features loaded: {len(self.feature_names)} features")
            
            # Load correlation-based drug categories from the same model directory
            # models_dir is: /project/menstrual_ml_model/outputs/models/menstrual_prediction_model
            # Categories file is now in the same directory
            categories_file = os.path.join(self.models_dir, "menstrual_correlation_categories.json")
            with open(categories_file, 'r') as f:
                self.drug_categories = json.load(f)
            logger.info(f"Drug categories loaded: {len(self.drug_categories)} categories")
            
            # Load metadata
            metadata_file = os.path.join(self.models_dir, f"{model_name}_metadata.json")
            with open(metadata_file, 'r') as f:
                self.metadata = json.load(f)
            logger.info(f"Model metadata loaded")
            
            # Log model performance
            performance = self.metadata.get('performance', {})
            logger.info(f"Model Performance - F1: {performance.get('f1_score', 'N/A'):.3f}, ROC AUC: {performance.get('roc_auc', 'N/A'):.3f}")
            
        except Exception as e:
            logger.error(f"Failed to load model components: {e}")
            raise
    
    def _initialize_rxnorm_mapper(self):
        """Initialize RxNorm drug mapper for comprehensive drug extraction"""
        try:
            logger.info("Initializing RxNorm drug mapper for ML model...")
            self.rxnorm_mapper = RxNormDrugMapper()
            logger.info("RxNorm drug mapper initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize RxNorm mapper: {e}")
            logger.warning("Falling back to basic drug extraction")
            self.rxnorm_mapper = None
    
    def extract_drugs_from_query(self, query: str) -> List[str]:
        """Extract drug names using LLM + RxNorm normalization pipeline"""
        
        # Step 1: Use LLM to intelligently extract potential drug names
        llm_extracted_drugs = self._llm_extract_drugs(query)
        
        # Step 2: Normalize with RxNorm if available
        if self.rxnorm_mapper:
            normalized_drugs = []
            for drug in llm_extracted_drugs:
                # Try to find normalized version in RxNorm
                normalized = self.rxnorm_mapper.normalize_drug_name(drug)
                if normalized and normalized not in [d.upper() for d in normalized_drugs]:
                    normalized_drugs.append(normalized)
            
            logger.info(f"LLM extracted: {llm_extracted_drugs} → RxNorm normalized: {normalized_drugs}")
            return normalized_drugs
        else:
            # If no RxNorm, just return LLM results
            logger.info(f"LLM extracted drugs (no RxNorm): {llm_extracted_drugs}")
            return llm_extracted_drugs
    
    def _llm_extract_drugs(self, query: str) -> List[str]:
        """Use LLM to intelligently extract drug names from query"""
        
        prompt = f"""Task: Find medication names in the text below.

Text: "{query}"

Find only medication names that appear in the text above. Do not include:
- Generic words (pill, tablet, medication)  
- Non-medical words (control, impact, help, symptoms)
- Conditions or diseases

Return format: drug1, drug2, drug3
If no medications found, return: NONE

Medication names from the text:"""

        try:
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "gemma3:1b",
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,  # Low temperature for consistent extraction
                        "max_tokens": 100
                    }
                },
                timeout=30
            )
            
            if response.status_code == 200:
                llm_response = response.json().get('response', '').strip()
                
                # Parse LLM response
                if llm_response.upper() == 'NONE' or not llm_response:
                    return []
                
                # Split by commas and clean up
                drugs = []
                for drug in llm_response.split(','):
                    cleaned = drug.strip().upper()
                    if cleaned and len(cleaned) > 2:
                        # Validate that the drug actually appears in the query
                        if self._validate_drug_in_query(cleaned, query):
                            drugs.append(cleaned)
                        else:
                            logger.debug(f"LLM hallucinated drug not in query: {cleaned}")
                
                logger.info(f"LLM extracted drugs: {drugs}")
                return drugs
                
            else:
                logger.error(f"LLM API call failed: {response.status_code}")
                return self._fallback_drug_extraction(query)
                
        except Exception as e:
            logger.error(f"LLM drug extraction failed: {e}")
            return self._fallback_drug_extraction(query)
    
    def _fallback_drug_extraction(self, query: str) -> List[str]:
        """Minimal fallback extraction if LLM fails"""
        # Very basic fallback - only extract from known drug categories
        extracted = []
        query_upper = query.upper()
        
        for category_drugs in self.drug_categories.values():
            for drug in category_drugs:
                if len(drug) > 3 and drug.upper() in query_upper:
                    extracted.append(drug)
        
        # Add essential common terms
        essential_terms = ['BIRTH CONTROL', 'CONTRACEPTIVE', 'ANTIDEPRESSANT']
        for term in essential_terms:
            if term in query_upper and term not in [d.upper() for d in extracted]:
                extracted.append(term)
        
        return extracted[:5]  # Limit to 5 to avoid noise
    
    def _validate_drug_in_query(self, drug_name: str, query: str) -> bool:
        """Validate that the drug name actually appears in the query"""
        query_upper = query.upper()
        drug_upper = drug_name.upper()
        
        # Direct match
        if drug_upper in query_upper:
            return True
        
        # Check for partial matches for common variations
        drug_parts = drug_upper.split()
        for part in drug_parts:
            if len(part) > 3 and part in query_upper:
                return True
        
        # Special cases
        special_cases = {
            'BIRTH CONTROL': ['BIRTH CONTROL', 'CONTRACEPTIVE', 'THE PILL', 'BIRTH CONTROL PILLS'],
            'ACETAMINOPHEN': ['ACETAMINOPHEN', 'TYLENOL', 'PARACETAMOL'],
            'IBUPROFEN': ['IBUPROFEN', 'ADVIL', 'MOTRIN']
        }
        
        for canonical, variants in special_cases.items():
            if drug_upper == canonical:
                for variant in variants:
                    if variant in query_upper:
                        return True
        
        return False
    
    def extract_demographics_from_query(self, query: str) -> Dict[str, Any]:
        """Extract demographic information from user query"""
        demographics = {}
        
        # Extract age
        age_patterns = [
            r'(?:i am|i\'m|age)\s*(\d{1,2})',
            r'(\d{1,2})\s*(?:years?\s*old|y\.?o\.?)',
            r'age\s*(\d{1,2})',
        ]
        
        for pattern in age_patterns:
            match = re.search(pattern, query.lower())
            if match:
                age = int(match.group(1))
                if 10 <= age <= 100:
                    demographics['age'] = age
                    break
        
        # Extract weight
        weight_patterns = [
            r'(\d{2,3})\s*(?:kg|kilos?|kilograms?)',
            r'(\d{2,3})\s*(?:lbs?|pounds?)',
            r'weigh\s*(\d{2,3})',
        ]
        
        for pattern in weight_patterns:
            match = re.search(pattern, query.lower())
            if match:
                weight = int(match.group(1))
                if 'lb' in pattern or 'pound' in pattern:
                    weight = weight * 0.453592
                if 40 <= weight <= 200:
                    demographics['weight'] = weight
                    break
        
        # Assume female for menstrual-related queries
        demographics['sex'] = 'F'
        
        logger.info(f"Extracted demographics: {demographics}")
        return demographics
    
    def _categorize_patient_drugs(self, drugs_string: str) -> Dict[str, int]:
        """Categorize drugs for a single patient using correlation-based categories."""
        category_counts = {category: 0 for category in self.drug_categories.keys()}
        
        if not drugs_string or drugs_string == 'NO_DRUGS':
            return category_counts
        
        # Parse patient drugs
        if isinstance(drugs_string, list):
            patient_drugs = [drug.strip().upper() for drug in drugs_string if drug.strip()]
        else:
            patient_drugs = [drug.strip().upper() for drug in drugs_string.split('|') if drug.strip()]
        
        # Count matches in each category
        for category, category_drugs in self.drug_categories.items():
            count = 0
            
            for patient_drug in patient_drugs:
                for category_drug in category_drugs:
                    # Use substring matching (case insensitive)
                    if category_drug.upper() in patient_drug or patient_drug in category_drug.upper():
                        count += 1
                        break  # Avoid double counting same drug
            
            # Cap the count to prevent extreme values
            category_counts[category] = min(count, 5)
        
        return category_counts
    
    def predict_menstrual_risk(self, 
                              patient_drugs: List[str], 
                              patient_age: Optional[int] = None, 
                              patient_weight: Optional[float] = None, 
                              patient_sex: str = 'F') -> Dict[str, Any]:
        """
        Predict menstrual disturbance risk using the new correlation-based model
        
        Args:
            patient_drugs: List of drug names
            patient_age: Patient age (optional)
            patient_weight: Patient weight (optional)  
            patient_sex: Patient sex ('F' or 'M')
        
        Returns:
            Dict with prediction results and explanations
        """
        try:
            # Create feature vector matching the trained model
            features = np.zeros(len(self.feature_names))
            feature_dict = {name: i for i, name in enumerate(self.feature_names)}
            
            # Fill demographic features
            if patient_age and 'age' in feature_dict:
                features[feature_dict['age']] = patient_age
            
            if patient_weight and 'wt' in feature_dict:
                features[feature_dict['wt']] = patient_weight
                
            # Handle sex encoding (one-hot encoded)
            if 'sex_F' in feature_dict:
                features[feature_dict['sex_F']] = 1 if patient_sex == 'F' else 0
            if 'sex_M' in feature_dict:
                features[feature_dict['sex_M']] = 1 if patient_sex == 'M' else 0
            if 'sex_UNK' in feature_dict:
                features[feature_dict['sex_UNK']] = 1 if patient_sex not in ['F', 'M'] else 0
            
            # Get drug category counts using correlation-based categorization
            drugs_string = ' | '.join(patient_drugs) if isinstance(patient_drugs, list) else patient_drugs
            category_counts = self._categorize_patient_drugs(drugs_string)
            
            # Fill drug category features
            drug_analysis = []
            for category, count in category_counts.items():
                if category in feature_dict:
                    features[feature_dict[category]] = count
                
                if count > 0:
                    drug_analysis.append({
                        'category': category,
                        'count': count,
                        'drugs': [drug for drug in patient_drugs if self._drug_in_category(drug, category)]
                    })
            
            # Make prediction
            risk_probability = self.model.predict_proba([features])[0][1]
            risk_prediction = self.model.predict([features])[0]
            
            # Interpret risk level
            if risk_probability > 0.7:
                risk_level = "HIGH"
                recommendation = "Strong recommendation to discuss menstrual patterns with healthcare provider immediately."
            elif risk_probability > 0.4:
                risk_level = "MODERATE"
                recommendation = "Monitor menstrual patterns closely and discuss any changes with healthcare provider."
            else:
                risk_level = "LOW"
                recommendation = "Low risk detected, but continue tracking menstrual patterns as part of regular health monitoring."
            
            # Categorize drugs by risk level for explanation
            high_risk_drugs = []
            moderate_risk_drugs = []
            
            for analysis in drug_analysis:
                if 'Menstrual' in analysis['category']:
                    high_risk_drugs.extend(analysis['drugs'])
                elif 'NonMenstrual_Exclusive' not in analysis['category']:
                    moderate_risk_drugs.extend(analysis['drugs'])
            
            # Generate explanation
            explanation = f"Based on analysis of {len(patient_drugs)} medication(s), "
            explanation += f"predicted {risk_level.lower()} risk ({risk_probability:.1%}) of menstrual disturbances.\n\n"
            
            if drug_analysis:
                explanation += "Drug category analysis:\n"
                for analysis in sorted(drug_analysis, key=lambda x: x['count'], reverse=True)[:3]:
                    category_name = analysis['category'].replace('_', ' ')
                    explanation += f"• {category_name}: {analysis['count']} drug(s)\n"
            
            return {
                "risk_probability": float(risk_probability),
                "risk_level": risk_level,
                "prediction": int(risk_prediction),
                "recommendation": recommendation,
                "drug_analysis": {
                    "high_risk_drugs": high_risk_drugs,
                    "moderate_risk_drugs": moderate_risk_drugs,
                    "category_counts": category_counts
                },
                "patient_info": {
                    "total_drugs": len(patient_drugs),
                    "age": patient_age,
                    "weight": patient_weight,
                    "sex": patient_sex
                },
                "explanation": explanation,
                "model_confidence": float(max(risk_probability, 1 - risk_probability)),
                "model_performance": {
                    "f1_score": self.metadata.get('performance', {}).get('f1_score', 0.744),
                    "roc_auc": self.metadata.get('performance', {}).get('roc_auc', 0.923),
                    "accuracy": self.metadata.get('performance', {}).get('accuracy', 0.875)
                }
            }
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return self._get_error_response(str(e))
    
    def _drug_in_category(self, drug: str, category: str) -> bool:
        """Check if a drug belongs to a specific category"""
        drug_upper = drug.upper()
        category_drugs = self.drug_categories.get(category, [])
        
        for category_drug in category_drugs:
            if category_drug.upper() in drug_upper or drug_upper in category_drug.upper():
                return True
        return False
    
    def batch_predict(self, patients_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Make predictions for multiple patients"""
        results = []
        
        for patient in patients_data:
            result = self.predict_menstrual_risk(
                patient_drugs=patient.get('drugs', []),
                patient_age=patient.get('age'),
                patient_weight=patient.get('weight'),
                patient_sex=patient.get('sex', 'F')
            )
            results.append(result)
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        return {
            "model_type": "RandomForestClassifier with Correlation-based Drug Categories",
            "feature_count": len(self.feature_names),
            "drug_categories": len(self.drug_categories),
            "total_drugs_categorized": sum(len(drugs) for drugs in self.drug_categories.values()),
            "performance_metrics": self.metadata.get('performance', {}),
            "training_date": self.metadata.get('training_date', 'Unknown'),
            "model_version": "correlation-based-v1.0"
        }
    
    def _get_error_response(self, error_msg: str) -> Dict[str, Any]:
        """Return error response with safe defaults"""
        return {
            "risk_probability": 0.0,
            "risk_level": "UNKNOWN",
            "prediction": 0,
            "recommendation": "Unable to assess risk due to technical error. Please consult healthcare provider.",
            "drug_analysis": {"high_risk_drugs": [], "moderate_risk_drugs": [], "category_counts": {}},
            "patient_info": {"total_drugs": 0},
            "explanation": f"Risk assessment failed: {error_msg}",
            "model_confidence": 0.0,
            "error": True
        }
    
    def analyze_query(self, query: str) -> Dict[str, Any]:
        """Complete analysis pipeline: extract info from query and predict risk"""
        logger.info(f"Analyzing query: {query}")
        
        # Extract information from query
        drugs = self.extract_drugs_from_query(query)
        demographics = self.extract_demographics_from_query(query)
        
        if not drugs:
            return {
                "risk_probability": 0.0,
                "risk_level": "UNKNOWN",
                "prediction": 0,
                "recommendation": "No medications detected in query. Please specify medications for risk assessment.",
                "drug_analysis": {"high_risk_drugs": [], "moderate_risk_drugs": [], "category_counts": {}},
                "patient_info": {"total_drugs": 0},
                "explanation": "Unable to assess risk - no medications identified in your question.",
                "model_confidence": 0.0,
                "drugs_found": False
            }
        
        # Make prediction
        result = self.predict_menstrual_risk(
            patient_drugs=drugs,
            patient_age=demographics.get('age'),
            patient_weight=demographics.get('weight'),
            patient_sex=demographics.get('sex', 'F')
        )
        
        result['drugs_found'] = True
        result['extracted_drugs'] = drugs
        result['extracted_demographics'] = demographics
        
        return result

    def analyze_with_llm_data(self, llm_extracted_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze using pre-extracted LLM data"""
        logger.info(f"Analyzing with LLM-extracted data")
        
        # Extract medications from LLM data
        medications = llm_extracted_data.get('medications', [])
        demographics = llm_extracted_data.get('demographics', {})
        
        if not medications:
            return {
                "risk_probability": 0.0,
                "risk_level": "UNKNOWN",
                "prediction": 0,
                "recommendation": "No medications detected in query. Please specify medications for risk assessment.",
                "drug_analysis": {"high_risk_drugs": [], "moderate_risk_drugs": [], "category_counts": {}},
                "patient_info": {"total_drugs": 0},
                "explanation": "Unable to assess risk - no medications identified.",
                "model_confidence": 0.0,
                "drugs_found": False
            }
        
        # Extract drug names from LLM medication objects
        if isinstance(medications[0], dict):
            drug_names = [med.get('name', med.get('medication', str(med))) for med in medications]
        else:
            drug_names = medications
        
        # Handle demographics
        age = demographics.get('age')
        weight = demographics.get('weight')
        
        # Convert string representations to proper types
        if age and isinstance(age, str) and age.isdigit():
            age = int(age)
        elif age in ['None', 'null', None]:
            age = None
            
        if weight and isinstance(weight, str):
            try:
                weight = float(weight)
            except:
                weight = None
        elif weight in ['None', 'null', None]:
            weight = None
        
        # Make prediction
        result = self.predict_menstrual_risk(
            patient_drugs=drug_names,
            patient_age=age,
            patient_weight=weight,
            patient_sex=demographics.get('gender', 'F')[0].upper() if demographics.get('gender') else 'F'
        )
        
        result['drugs_found'] = True
        result['extracted_drugs'] = drug_names
        result['extracted_demographics'] = demographics
        
        return result


def test_predictor():
    """Test the predictor with sample queries"""
    print("Testing New Correlation-Based Menstrual Risk Predictor")
    print("="*60)
    
    try:
        predictor = MenstrualRiskPredictor()
        
        # Display model info
        model_info = predictor.get_model_info()
        print(f"Model: {model_info['model_type']}")
        print(f"Features: {model_info['feature_count']}")
        print(f"Drug Categories: {model_info['drug_categories']}")
        print(f"Total Drugs: {model_info['total_drugs_categorized']}")
        performance = model_info['performance_metrics']
        print(f"Performance - F1: {performance.get('f1_score', 'N/A'):.3f}, ROC AUC: {performance.get('roc_auc', 'N/A'):.3f}")
        
        test_queries = [
            "I'm taking Mirena IUD and Zoloft, I'm 28 years old. Will this affect my period?",
            "I'm on birth control pills and wondering about irregular periods",
            "Does Levothyroxine cause menstrual problems? I'm 35.",
            "I take vitamin D supplements daily",
            "I'm 30 and taking sertraline for depression, should I worry about my cycle?"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\nTest {i}: {query}")
            print("-" * 50)
            
            result = predictor.analyze_query(query)
            
            if result.get('drugs_found'):
                print(f"Risk Level: {result['risk_level']}")
                print(f"Risk Probability: {result['risk_probability']:.1%}")
                print(f"Drugs Found: {result['extracted_drugs']}")
                print(f"High-risk drugs: {result['drug_analysis']['high_risk_drugs']}")
                print(f"Recommendation: {result['recommendation']}")
            else:
                print(f"Issue: {result['explanation']}")
        
        print(f"\nPredictor test completed!")
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_predictor()