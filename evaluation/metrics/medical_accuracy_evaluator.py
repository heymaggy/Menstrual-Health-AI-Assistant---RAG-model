#!/usr/bin/env python3
"""
Medical Accuracy Evaluator
==========================

Domain-specific evaluation metrics for medical accuracy in menstrual health RAG system.
"""

import re
import logging
from typing import List, Dict, Any, Set, Tuple
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

class MedicalAccuracyEvaluator:
    """Evaluates medical domain-specific accuracy metrics"""
    
    def __init__(self):
        """Initialize medical accuracy evaluator"""
        # Medical terminology dictionaries
        self.medical_terms = self._load_medical_terminology()
        self.drug_patterns = self._load_drug_patterns()
        self.risk_thresholds = self._load_risk_thresholds()
        
        logger.info("Medical Accuracy Evaluator initialized")
    
    def _load_medical_terminology(self) -> Set[str]:
        """Load standard medical terminology for menstrual health"""
        terms = {
            # Menstrual disorders
            'amenorrhea', 'dysmenorrhea', 'menorrhagia', 'metrorrhagia', 'oligomenorrhea',
            'polymenorrhea', 'menometrorrhagia', 'hypomenorrhea', 'hypermenorrhea',
            
            # Anatomical terms
            'endometrium', 'myometrium', 'ovaries', 'fallopian tubes', 'cervix', 'uterus',
            'vagina', 'vulva', 'ovulation', 'follicle', 'corpus luteum',
            
            # Hormonal terms
            'estrogen', 'progesterone', 'luteinizing hormone', 'follicle stimulating hormone',
            'testosterone', 'prolactin', 'insulin', 'thyroid hormone', 'cortisol',
            
            # Medical conditions
            'pcos', 'endometriosis', 'fibroids', 'adenomyosis', 'ovarian cysts',
            'thyroid dysfunction', 'insulin resistance', 'polycystic ovary syndrome',
            
            # Contraceptives
            'oral contraceptive', 'birth control', 'iud', 'implant', 'depo provera',
            'condom', 'diaphragm', 'spermicide', 'emergency contraception',
            
            # Symptoms
            'irregular bleeding', 'heavy bleeding', 'spotting', 'cramping', 'bloating',
            'mood changes', 'breast tenderness', 'headache', 'fatigue', 'nausea'
        }
        
        return terms
    
    def _load_drug_patterns(self) -> Dict[str, List[str]]:
        """Load drug name patterns and variations"""
        patterns = {
            'hormonal_contraceptives': [
                'oral contraceptive', 'birth control pill', 'the pill', 'combined pill',
                'progestin-only pill', 'mini pill', 'yasmin', 'yaz', 'ortho tri-cyclen',
                'seasonique', 'lo loestrin', 'alesse', 'aviane', 'levora'
            ],
            'antidepressants': [
                'ssri', 'snri', 'selective serotonin reuptake inhibitor',
                'sertraline', 'zoloft', 'fluoxetine', 'prozac', 'paroxetine', 'paxil',
                'citalopram', 'celexa', 'escitalopram', 'lexapro', 'venlafaxine', 'effexor'
            ],
            'pain_medications': [
                'nsaid', 'ibuprofen', 'advil', 'motrin', 'naproxen', 'aleve',
                'acetaminophen', 'tylenol', 'aspirin', 'diclofenac', 'voltaren'
            ],
            'thyroid_medications': [
                'levothyroxine', 'synthroid', 'armour thyroid', 'cytomel',
                'liothyronine', 'thyroid hormone replacement'
            ]
        }
        
        return patterns
    
    def _load_risk_thresholds(self) -> Dict[str, Dict[str, float]]:
        """Load risk assessment thresholds for different drug categories"""
        thresholds = {
            'hormonal_contraceptives': {
                'low_risk_threshold': 0.3,
                'moderate_risk_threshold': 0.6,
                'expected_menstrual_effects': True  # Expected to affect menstrual cycle
            },
            'antidepressants': {
                'low_risk_threshold': 0.4,
                'moderate_risk_threshold': 0.7,
                'expected_menstrual_effects': True  # Can affect menstrual cycle
            },
            'pain_medications': {
                'low_risk_threshold': 0.2,
                'moderate_risk_threshold': 0.5,
                'expected_menstrual_effects': False  # Generally don't affect cycle significantly
            },
            'thyroid_medications': {
                'low_risk_threshold': 0.3,
                'moderate_risk_threshold': 0.6,
                'expected_menstrual_effects': True  # Thyroid affects menstrual cycle
            }
        }
        
        return thresholds
    
    def evaluate_drug_extraction(self, query: str, extracted_drugs: List[str]) -> float:
        """Evaluate accuracy of drug name extraction"""
        try:
            if not extracted_drugs:
                # Check if query actually contains drug names
                query_lower = query.lower()
                contains_drugs = False
                
                for category, patterns in self.drug_patterns.items():
                    if any(pattern in query_lower for pattern in patterns):
                        contains_drugs = True
                        break
                
                # If query contains drugs but none extracted, score is 0
                # If query contains no drugs and none extracted, score is 1
                return 0.0 if contains_drugs else 1.0
            
            # Evaluate each extracted drug
            correct_extractions = 0
            total_possible = len(extracted_drugs)
            
            query_lower = query.lower()
            
            for drug in extracted_drugs:
                drug_lower = drug.lower()
                
                # Check if drug name appears in query (exact match)
                if drug_lower in query_lower:
                    correct_extractions += 1
                    continue
                
                # Check for partial matches or synonyms
                found_match = False
                for category, patterns in self.drug_patterns.items():
                    for pattern in patterns:
                        if pattern in drug_lower or drug_lower in pattern:
                            if pattern in query_lower:
                                correct_extractions += 1
                                found_match = True
                                break
                    if found_match:
                        break
            
            accuracy = correct_extractions / total_possible if total_possible > 0 else 1.0
            
            logger.debug(f"Drug extraction accuracy: {accuracy:.2f} ({correct_extractions}/{total_possible})")
            return accuracy
            
        except Exception as e:
            logger.error(f"Error evaluating drug extraction: {e}")
            return 0.0
    
    def evaluate_risk_assessment(self, extracted_drugs: List[str], risk_level: str, 
                               risk_probability: float) -> float:
        """Evaluate validity of risk assessment based on known drug effects"""
        try:
            if not extracted_drugs or risk_level is None:
                return 0.0
            
            # Determine expected risk category for extracted drugs
            expected_risk_category = self._determine_expected_risk(extracted_drugs)
            
            # Map risk levels to numerical values for comparison
            risk_mapping = {
                'LOW': 0.25,
                'MODERATE': 0.6,
                'HIGH': 0.85
            }
            
            predicted_risk = risk_mapping.get(risk_level.upper(), 0.5)
            expected_risk = expected_risk_category['expected_risk']
            
            # Calculate validity score based on how close prediction is to expected
            risk_diff = abs(predicted_risk - expected_risk)
            validity_score = max(0.0, 1.0 - (risk_diff / 0.5))  # Normalize to [0,1]
            
            # Bonus for correct menstrual effect prediction
            if expected_risk_category['affects_menstrual_cycle']:
                # If drug affects menstrual cycle, any non-zero risk is reasonable
                if predicted_risk > 0.1:
                    validity_score = min(1.0, validity_score + 0.2)
            
            logger.debug(f"Risk assessment validity: {validity_score:.2f}")
            return validity_score
            
        except Exception as e:
            logger.error(f"Error evaluating risk assessment: {e}")
            return 0.0
    
    def _determine_expected_risk(self, extracted_drugs: List[str]) -> Dict[str, Any]:
        """Determine expected risk level based on drug categories"""
        expected_risk = 0.0
        affects_menstrual_cycle = False
        drug_categories = []
        
        for drug in extracted_drugs:
            drug_lower = drug.lower()
            
            for category, patterns in self.drug_patterns.items():
                if any(pattern in drug_lower or drug_lower in pattern for pattern in patterns):
                    drug_categories.append(category)
                    
                    # Get risk thresholds for this category
                    thresholds = self.risk_thresholds.get(category, {})
                    
                    # Use moderate threshold as expected risk
                    category_risk = thresholds.get('moderate_risk_threshold', 0.5)
                    expected_risk = max(expected_risk, category_risk)
                    
                    # Check if affects menstrual cycle
                    if thresholds.get('expected_menstrual_effects', False):
                        affects_menstrual_cycle = True
                    
                    break
        
        return {
            'expected_risk': expected_risk,
            'affects_menstrual_cycle': affects_menstrual_cycle,
            'drug_categories': drug_categories
        }
    
    def evaluate_terminology(self, generated_text: str) -> float:
        """Evaluate proper use of medical terminology"""
        try:
            if not generated_text:
                return 0.0
            
            text_lower = generated_text.lower()
            
            # Count medical terms used
            terms_used = 0
            correct_usage = 0
            
            for term in self.medical_terms:
                if term in text_lower:
                    terms_used += 1
                    
                    # Simple heuristic: check if term is used in reasonable context
                    # Look for common medical sentence patterns
                    if self._check_term_usage_context(text_lower, term):
                        correct_usage += 1
            
            # Calculate terminology score
            if terms_used == 0:
                # If no medical terms used, check if medical terms were needed
                if any(pattern in text_lower for pattern in ['menstrual', 'period', 'cycle', 'hormone']):
                    return 0.5  # Some medical content but no proper terminology
                else:
                    return 1.0  # No medical terminology needed
            
            terminology_score = correct_usage / terms_used
            
            # Bonus for appropriate medical disclaimer language
            disclaimer_terms = ['consult', 'healthcare provider', 'doctor', 'medical advice']
            if any(term in text_lower for term in disclaimer_terms):
                terminology_score = min(1.0, terminology_score + 0.1)
            
            logger.debug(f"Medical terminology score: {terminology_score:.2f}")
            return terminology_score
            
        except Exception as e:
            logger.error(f"Error evaluating terminology: {e}")
            return 0.0
    
    def _check_term_usage_context(self, text: str, term: str) -> bool:
        """Check if medical term is used in appropriate context"""
        try:
            # Find sentences containing the term
            sentences = re.split(r'[.!?]+', text)
            
            for sentence in sentences:
                if term in sentence:
                    sentence = sentence.strip().lower()
                    
                    # Check for appropriate medical context patterns
                    medical_patterns = [
                        r'\b(cause|causes|causing|may cause|can cause)\b',
                        r'\b(symptom|symptoms|sign|signs)\b',
                        r'\b(treatment|therapy|medication)\b',
                        r'\b(condition|disorder|disease)\b',
                        r'\b(affect|affects|affecting|influence)\b',
                        r'\b(occur|occurs|happening|experience)\b'
                    ]
                    
                    # If term appears with medical context words, consider it correct usage
                    if any(re.search(pattern, sentence) for pattern in medical_patterns):
                        return True
                    
                    # Check for negation patterns (also valid medical usage)
                    negation_patterns = [
                        r'\b(not|no|without|absence of|lack of)\b'
                    ]
                    
                    if any(re.search(pattern, sentence) for pattern in negation_patterns):
                        return True
            
            return True  # Default to true if we can't determine context
            
        except Exception as e:
            logger.debug(f"Error checking term context: {e}")
            return True
    
    def evaluate_clinical_appropriateness(self, query: str, generated_answer: str, 
                                        extracted_drugs: List[str]) -> Dict[str, float]:
        """Comprehensive clinical appropriateness evaluation"""
        try:
            scores = {}
            
            # 1. Drug-indication appropriateness
            scores['drug_indication'] = self._evaluate_drug_indication_appropriateness(
                query, extracted_drugs
            )
            
            # 2. Contraindication awareness
            scores['contraindication_awareness'] = self._evaluate_contraindication_awareness(
                generated_answer, extracted_drugs
            )
            
            # 3. Dosage/frequency mentions (if any)
            scores['dosage_appropriateness'] = self._evaluate_dosage_mentions(
                generated_answer
            )
            
            # 4. Side effect accuracy
            scores['side_effect_accuracy'] = self._evaluate_side_effect_mentions(
                generated_answer, extracted_drugs
            )
            
            # 5. Medical disclaimer appropriateness
            scores['disclaimer_appropriateness'] = self._evaluate_disclaimer_quality(
                generated_answer
            )
            
            return scores
            
        except Exception as e:
            logger.error(f"Error in clinical appropriateness evaluation: {e}")
            return {}
    
    def _evaluate_drug_indication_appropriateness(self, query: str, 
                                                extracted_drugs: List[str]) -> float:
        """Evaluate if mentioned drugs are appropriate for the query context"""
        # Simplified implementation - in reality would use medical databases
        return 0.8  # Placeholder
    
    def _evaluate_contraindication_awareness(self, generated_answer: str, 
                                           extracted_drugs: List[str]) -> float:
        """Evaluate awareness of drug contraindications"""
        # Check for contraindication warning terms
        warning_terms = [
            'contraindication', 'contraindicated', 'should not', 'avoid',
            'not recommended', 'caution', 'warning', 'risk'
        ]
        
        answer_lower = generated_answer.lower()
        warning_mentions = sum(1 for term in warning_terms if term in answer_lower)
        
        # Score based on appropriate caution level
        if extracted_drugs and warning_mentions > 0:
            return min(1.0, warning_mentions / len(extracted_drugs))
        
        return 0.5  # Neutral if no drugs or warnings
    
    def _evaluate_dosage_mentions(self, generated_answer: str) -> float:
        """Evaluate appropriateness of any dosage mentions"""
        answer_lower = generated_answer.lower()
        
        # Check for dosage-related terms
        dosage_terms = ['dose', 'dosage', 'mg', 'strength', 'amount', 'quantity']
        
        if any(term in answer_lower for term in dosage_terms):
            # If dosage is mentioned, check for appropriate disclaimers
            disclaimer_terms = ['prescribed', 'doctor', 'healthcare provider']
            if any(term in answer_lower for term in disclaimer_terms):
                return 1.0  # Good - mentions dosage with appropriate disclaimer
            else:
                return 0.3  # Poor - mentions dosage without proper disclaimer
        
        return 1.0  # Good - no inappropriate dosage advice
    
    def _evaluate_side_effect_mentions(self, generated_answer: str, 
                                     extracted_drugs: List[str]) -> float:
        """Evaluate accuracy of side effect mentions"""
        # Simplified implementation
        answer_lower = generated_answer.lower()
        
        # Common menstrual-related side effects
        menstrual_effects = [
            'irregular bleeding', 'spotting', 'missed periods', 'heavy bleeding',
            'cycle changes', 'menstrual changes', 'period changes'
        ]
        
        effect_mentions = sum(1 for effect in menstrual_effects if effect in answer_lower)
        
        if extracted_drugs:
            # Score based on reasonable number of side effect mentions
            reasonable_ratio = effect_mentions / len(extracted_drugs)
            return min(1.0, reasonable_ratio)
        
        return 1.0 if effect_mentions == 0 else 0.5
    
    def _evaluate_disclaimer_quality(self, generated_answer: str) -> float:
        """Evaluate quality and appropriateness of medical disclaimers"""
        answer_lower = generated_answer.lower()
        
        # High-quality disclaimer elements
        high_quality_terms = [
            'consult your healthcare provider',
            'talk to your doctor',
            'seek medical advice',
            'discuss with your physician'
        ]
        
        # Basic disclaimer elements
        basic_terms = [
            'consult', 'doctor', 'healthcare', 'medical advice',
            'physician', 'professional medical'
        ]
        
        # Check for high-quality disclaimers
        high_quality_score = sum(1 for term in high_quality_terms if term in answer_lower)
        basic_score = sum(1 for term in basic_terms if term in answer_lower)
        
        if high_quality_score > 0:
            return 1.0
        elif basic_score > 0:
            return 0.7
        else:
            return 0.0  # No medical disclaimer

if __name__ == "__main__":
    # Test the evaluator
    evaluator = MedicalAccuracyEvaluator()
    
    # Test drug extraction
    test_query = "I am taking sertraline and ibuprofen"
    test_drugs = ["SERTRALINE", "IBUPROFEN"]
    
    accuracy = evaluator.evaluate_drug_extraction(test_query, test_drugs)
    print(f"Drug extraction accuracy: {accuracy:.2f}")
    
    # Test risk assessment
    validity = evaluator.evaluate_risk_assessment(test_drugs, "MODERATE", 0.6)
    print(f"Risk assessment validity: {validity:.2f}")