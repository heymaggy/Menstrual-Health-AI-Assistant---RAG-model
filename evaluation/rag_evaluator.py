#!/usr/bin/env python3
"""
Comprehensive RAG Evaluation Framework
=====================================

Advanced evaluation system for menstrual health RAG system combining:
- LlamaIndex-based metrics (Faithfulness, Relevancy, Correctness)
- RAGAS framework integration
- Medical domain-specific metrics
- FAERS-specific evaluation
"""

import os
import sys
import json
import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime
import asyncio
from dataclasses import dataclass, asdict
import pickle
import warnings
warnings.filterwarnings("ignore")

# Add parent directory to path to import menstrual_ai modules
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from menstrual_ai.core.intelligent_unified_system import IntelligentUnifiedSystem

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class EvaluationResult:
    """Standardized evaluation result structure"""
    query: str
    query_type: str
    generated_answer: str
    retrieved_contexts: List[Dict[str, Any]]
    ml_analysis: Dict[str, Any]
    
    # Core RAG metrics
    faithfulness_score: float = 0.0
    relevancy_score: float = 0.0
    correctness_score: float = 0.0
    
    # RAGAS metrics
    context_precision: float = 0.0
    context_recall: float = 0.0
    answer_relevancy: float = 0.0
    
    # Medical domain metrics
    drug_extraction_accuracy: float = 0.0
    risk_assessment_validity: float = 0.0
    medical_terminology_score: float = 0.0
    
    # FAERS-specific metrics
    case_retrieval_precision: float = 0.0
    temporal_consistency: float = 0.0
    demographic_matching: float = 0.0
    
    # Performance metrics
    response_time: float = 0.0
    retrieval_time: float = 0.0
    generation_time: float = 0.0
    
    # Error analysis
    errors: List[str] = None
    warnings: List[str] = None
    
    def __post_init__(self):
        if self.errors is None:
            self.errors = []
        if self.warnings is None:
            self.warnings = []

class RAGEvaluator:
    """Comprehensive RAG evaluation system for menstrual health AI"""
    
    def __init__(self, output_dir: str = "evaluation/results"):
        """Initialize the evaluation framework"""
        self.output_dir = output_dir
        self.rag_system = IntelligentUnifiedSystem()
        self.evaluation_results: List[EvaluationResult] = []
        
        # Create output directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f"{output_dir}/detailed", exist_ok=True)
        os.makedirs(f"{output_dir}/aggregated", exist_ok=True)
        
        # Initialize evaluation components
        self.llm_evaluator = None  # Will be initialized with LlamaIndex evaluators
        self.ragas_evaluator = None  # Will be initialized with RAGAS
        self.medical_evaluator = None  # Custom medical domain evaluator
        
        logger.info("RAG Evaluator initialized")
    
    def initialize_system(self) -> bool:
        """Initialize the RAG system and evaluation components"""
        try:
            # Initialize RAG system
            if not self.rag_system.initialize():
                logger.error("Failed to initialize RAG system")
                return False
            
            # Initialize evaluation components
            self._initialize_llm_evaluators()
            self._initialize_ragas_evaluators()
            self._initialize_medical_evaluators()
            
            logger.info("✅ Evaluation system fully initialized")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize evaluation system: {e}")
            return False
    
    def _initialize_llm_evaluators(self):
        """Initialize LlamaIndex-based evaluators"""
        try:
            # Note: In a real implementation, you would import and initialize:
            # from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator
            # However, since we don't have LlamaIndex installed, we'll create mock evaluators
            
            logger.info("LLM evaluators initialized (mock implementation)")
            self.llm_evaluator = True
            
        except Exception as e:
            logger.warning(f"Failed to initialize LLM evaluators: {e}")
            self.llm_evaluator = None
    
    def _initialize_ragas_evaluators(self):
        """Initialize RAGAS framework evaluators"""
        try:
            # Note: In a real implementation, you would import and initialize RAGAS:
            # from ragas import evaluate
            # from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
            
            logger.info("RAGAS evaluators initialized (mock implementation)")
            self.ragas_evaluator = True
            
        except Exception as e:
            logger.warning(f"Failed to initialize RAGAS evaluators: {e}")
            self.ragas_evaluator = None
    
    def _initialize_medical_evaluators(self):
        """Initialize medical domain-specific evaluators"""
        try:
            from evaluation.metrics.medical_accuracy_evaluator import MedicalAccuracyEvaluator
            self.medical_evaluator = MedicalAccuracyEvaluator()
            logger.info("Medical evaluators initialized")
            
        except Exception as e:
            logger.warning(f"Failed to initialize medical evaluators: {e}")
            self.medical_evaluator = None
    
    async def evaluate_query(self, query: str, expected_answer: str = None, 
                           ground_truth_contexts: List[str] = None) -> EvaluationResult:
        """Evaluate a single query through the complete pipeline"""
        
        start_time = datetime.now()
        
        try:
            # Process query through RAG system
            logger.info(f"Evaluating query: {query[:50]}...")
            
            retrieval_start = datetime.now()
            result = self.rag_system.process_query(query)
            retrieval_time = (datetime.now() - retrieval_start).total_seconds()
            
            if not result.get('success', False):
                logger.error(f"Query processing failed: {result.get('error')}")
                return EvaluationResult(
                    query=query,
                    query_type="unknown",
                    generated_answer="Error in processing",
                    retrieved_contexts=[],
                    ml_analysis={},
                    errors=[result.get('error', 'Unknown error')]
                )
            
            # Extract components
            generated_answer = result.get('conversational_response', '')
            retrieved_contexts = result.get('vector_cases', [])
            ml_analysis = result.get('ml_analysis', {})
            query_type = result.get('query_type', {}).get('query_category', 'unknown')
            
            # Initialize evaluation result
            eval_result = EvaluationResult(
                query=query,
                query_type=query_type,
                generated_answer=generated_answer,
                retrieved_contexts=retrieved_contexts,
                ml_analysis=ml_analysis,
                retrieval_time=retrieval_time
            )
            
            # Evaluate using different frameworks
            generation_start = datetime.now()
            
            # 1. LlamaIndex-based evaluation
            if self.llm_evaluator:
                await self._evaluate_with_llamaindex(eval_result, expected_answer)
            
            # 2. RAGAS evaluation
            if self.ragas_evaluator:
                await self._evaluate_with_ragas(eval_result, ground_truth_contexts)
            
            # 3. Medical domain evaluation
            if self.medical_evaluator:
                await self._evaluate_medical_accuracy(eval_result)
            
            # 4. FAERS-specific evaluation
            await self._evaluate_faers_specific(eval_result)
            
            eval_result.generation_time = (datetime.now() - generation_start).total_seconds()
            eval_result.response_time = (datetime.now() - start_time).total_seconds()
            
            logger.info(f"Query evaluation completed in {eval_result.response_time:.2f}s")
            return eval_result
            
        except Exception as e:
            logger.error(f"Evaluation failed for query: {e}")
            return EvaluationResult(
                query=query,
                query_type="error",
                generated_answer="",
                retrieved_contexts=[],
                ml_analysis={},
                errors=[str(e)],
                response_time=(datetime.now() - start_time).total_seconds()
            )
    
    async def _evaluate_with_llamaindex(self, eval_result: EvaluationResult, expected_answer: str = None):
        """Evaluate using LlamaIndex metrics"""
        try:
            # Mock implementation - in real scenario, use actual LlamaIndex evaluators
            
            # Faithfulness: measure if answer is faithful to retrieved contexts
            eval_result.faithfulness_score = self._calculate_faithfulness(eval_result)
            
            # Relevancy: measure if retrieved contexts are relevant to query
            if eval_result.retrieved_contexts:
                # Use similarity scores from retrieval
                similarities = [ctx.get('similarity', 0) for ctx in eval_result.retrieved_contexts]
                eval_result.relevancy_score = np.mean(similarities) if similarities else 0.0
            
            # Correctness: compare with expected answer using improved similarity
            if expected_answer:
                eval_result.correctness_score = self._calculate_semantic_correctness(
                    eval_result.generated_answer, expected_answer
                )
            
            logger.debug("LlamaIndex evaluation completed")
            
        except Exception as e:
            eval_result.errors.append(f"LlamaIndex evaluation error: {e}")
    
    async def _evaluate_with_ragas(self, eval_result: EvaluationResult, ground_truth_contexts: List[str] = None):
        """Evaluate using RAGAS framework"""
        try:
            # Mock implementation - in real scenario, use actual RAGAS
            
            # Context Precision: signal-to-noise ratio of retrieved contexts
            if eval_result.retrieved_contexts:
                # Use similarity scores as proxy for precision
                similarities = [ctx.get('similarity', 0) for ctx in eval_result.retrieved_contexts]
                # Higher similarity contexts contribute more to precision
                eval_result.context_precision = np.mean([s for s in similarities if s > 0.5]) if similarities else 0.0
            
            # Context Recall: whether all relevant info was retrieved
            if ground_truth_contexts and eval_result.retrieved_contexts:
                # Check overlap between ground truth and retrieved contexts
                retrieved_text = ' '.join([ctx.get('document', '') for ctx in eval_result.retrieved_contexts])
                gt_text = ' '.join(ground_truth_contexts)
                
                gt_terms = set(gt_text.lower().split())
                retrieved_terms = set(retrieved_text.lower().split())
                
                if gt_terms:
                    eval_result.context_recall = len(gt_terms.intersection(retrieved_terms)) / len(gt_terms)
            else:
                # Estimate context recall based on query coverage and drug matching
                eval_result.context_recall = self._estimate_context_recall(eval_result)
            
            # Answer Relevancy: how relevant the answer is to the query
            eval_result.answer_relevancy = self._calculate_answer_relevancy(
                eval_result.query, eval_result.generated_answer
            )
            
            logger.debug("RAGAS evaluation completed")
            
        except Exception as e:
            eval_result.errors.append(f"RAGAS evaluation error: {e}")
    
    async def _evaluate_medical_accuracy(self, eval_result: EvaluationResult):
        """Evaluate medical domain-specific accuracy"""
        try:
            if not self.medical_evaluator:
                return
            
            # Evaluate drug extraction accuracy
            extracted_drugs = eval_result.ml_analysis.get('extracted_drugs', [])
            eval_result.drug_extraction_accuracy = self.medical_evaluator.evaluate_drug_extraction(
                eval_result.query, extracted_drugs
            )
            
            # Evaluate risk assessment validity
            risk_level = eval_result.ml_analysis.get('risk_level')
            risk_prob = eval_result.ml_analysis.get('risk_probability', 0)
            eval_result.risk_assessment_validity = self.medical_evaluator.evaluate_risk_assessment(
                extracted_drugs, risk_level, risk_prob
            )
            
            # Evaluate medical terminology usage
            eval_result.medical_terminology_score = self.medical_evaluator.evaluate_terminology(
                eval_result.generated_answer
            )
            
            logger.debug("Medical accuracy evaluation completed")
            
        except Exception as e:
            eval_result.errors.append(f"Medical evaluation error: {e}")
    
    async def _evaluate_faers_specific(self, eval_result: EvaluationResult):
        """Evaluate FAERS-specific metrics"""
        try:
            # Case Retrieval Precision: quality of retrieved FAERS cases
            if eval_result.retrieved_contexts:
                # Check if cases contain relevant drug information
                extracted_drugs = eval_result.ml_analysis.get('extracted_drugs', [])
                relevant_cases = 0
                
                for context in eval_result.retrieved_contexts:
                    case_text = context.get('document', '').lower()
                    if any(drug.lower() in case_text for drug in extracted_drugs):
                        relevant_cases += 1
                
                eval_result.case_retrieval_precision = relevant_cases / len(eval_result.retrieved_contexts)
            
            # Temporal Consistency: check if cases are from reasonable time periods
            current_year = datetime.now().year
            temporal_scores = []
            
            for context in eval_result.retrieved_contexts:
                case_text = context.get('document', '')
                # Extract year mentions (simple heuristic)
                import re
                years = re.findall(r'\b(19|20)\d{2}\b', case_text)
                if years:
                    case_year = int(years[0])
                    # Cases within last 20 years are considered temporally relevant
                    temporal_score = max(0, 1 - (current_year - case_year) / 20)
                    temporal_scores.append(temporal_score)
                else:
                    temporal_scores.append(0.5)  # Unknown temporal relevance
            
            eval_result.temporal_consistency = np.mean(temporal_scores) if temporal_scores else 0.0
            
            # Demographic Matching: check if cases match query demographics
            demographics = eval_result.ml_analysis.get('extracted_demographics', {})
            if demographics and eval_result.retrieved_contexts:
                matching_cases = 0
                for context in eval_result.retrieved_contexts:
                    case_text = context.get('document', '').lower()
                    
                    # Check for age/gender matching
                    if demographics.get('age'):
                        age_str = str(demographics['age'])
                        if age_str in case_text or f"aged {age_str}" in case_text:
                            matching_cases += 0.5
                    
                    if demographics.get('sex'):
                        sex = demographics['sex'].lower()
                        if sex in case_text or ('female' in case_text and sex == 'f'):
                            matching_cases += 0.5
                
                eval_result.demographic_matching = matching_cases / len(eval_result.retrieved_contexts)
            
            logger.debug("FAERS-specific evaluation completed")
            
        except Exception as e:
            eval_result.errors.append(f"FAERS evaluation error: {e}")
    
    def save_result(self, eval_result: EvaluationResult, filename: str = None):
        """Save individual evaluation result"""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"eval_result_{timestamp}.json"
        
        filepath = os.path.join(self.output_dir, "detailed", filename)
        
        with open(filepath, 'w') as f:
            json.dump(asdict(eval_result), f, indent=2, default=str)
        
        logger.info(f"Evaluation result saved to {filepath}")
    
    def add_result(self, eval_result: EvaluationResult):
        """Add result to evaluation collection"""
        self.evaluation_results.append(eval_result)
    
    def get_aggregated_metrics(self) -> Dict[str, Any]:
        """Calculate aggregated metrics across all evaluations"""
        if not self.evaluation_results:
            return {}
        
        metrics = {
            'total_evaluations': len(self.evaluation_results),
            'query_type_distribution': {},
            'average_metrics': {},
            'performance_metrics': {},
            'error_analysis': {}
        }
        
        # Calculate averages for each metric
        metric_fields = [
            'faithfulness_score', 'relevancy_score', 'correctness_score',
            'context_precision', 'context_recall', 'answer_relevancy',
            'drug_extraction_accuracy', 'risk_assessment_validity', 'medical_terminology_score',
            'case_retrieval_precision', 'temporal_consistency', 'demographic_matching',
            'response_time', 'retrieval_time', 'generation_time'
        ]
        
        for field in metric_fields:
            values = [getattr(result, field) for result in self.evaluation_results 
                     if getattr(result, field, 0) > 0]
            if values:
                metrics['average_metrics'][field] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'median': np.median(values)
                }
        
        # Query type distribution
        query_types = [result.query_type for result in self.evaluation_results]
        unique_types = set(query_types)
        for qtype in unique_types:
            metrics['query_type_distribution'][qtype] = query_types.count(qtype)
        
        # Error analysis
        all_errors = []
        all_warnings = []
        for result in self.evaluation_results:
            all_errors.extend(result.errors)
            all_warnings.extend(result.warnings)
        
        metrics['error_analysis'] = {
            'total_errors': len(all_errors),
            'total_warnings': len(all_warnings),
            'error_rate': len([r for r in self.evaluation_results if r.errors]) / len(self.evaluation_results),
            'common_errors': list(set(all_errors))[:10]  # Top 10 unique errors
        }
        
        return metrics
    
    def save_aggregated_results(self, filename: str = None):
        """Save aggregated evaluation results"""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"aggregated_results_{timestamp}.json"
        
        filepath = os.path.join(self.output_dir, "aggregated", filename)
        
        aggregated = {
            'evaluation_summary': self.get_aggregated_metrics(),
            'individual_results': [asdict(result) for result in self.evaluation_results],
            'metadata': {
                'evaluation_timestamp': datetime.now().isoformat(),
                'total_queries': len(self.evaluation_results),
                'evaluator_version': '1.0.0'
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(aggregated, f, indent=2, default=str)
        
        logger.info(f"Aggregated results saved to {filepath}")
        return filepath
    
    def _calculate_semantic_correctness(self, generated_answer: str, expected_answer: str) -> float:
        """Calculate improved correctness score using semantic similarity"""
        try:
            # Clean and extract key content
            generated_clean = self._extract_key_medical_content(generated_answer)
            expected_clean = self._extract_key_medical_content(expected_answer)
            
            # Key medical terms matching
            generated_terms = set(generated_clean.lower().split())
            expected_terms = set(expected_clean.lower().split())
            
            if not expected_terms:
                return 1.0 if not generated_terms else 0.0
            
            # Calculate weighted similarity
            # 1. Key term coverage (40%)
            term_coverage = len(generated_terms.intersection(expected_terms)) / len(expected_terms)
            
            # 2. Medical concept matching (40%)
            concept_score = self._calculate_medical_concept_match(generated_clean, expected_clean)
            
            # 3. Structure and completeness (20%)
            structure_score = self._calculate_structure_score(generated_answer, expected_answer)
            
            # Weighted final score
            correctness_score = (term_coverage * 0.4) + (concept_score * 0.4) + (structure_score * 0.2)
            
            return min(1.0, correctness_score)
            
        except Exception as e:
            logger.debug(f"Error in semantic correctness calculation: {e}")
            return 0.0
    
    def _extract_key_medical_content(self, text: str) -> str:
        """Extract key medical content, removing formatting and disclaimers"""
        import re
        
        # Remove disclaimers and legal text
        disclaimer_patterns = [
            r'\*.*?\*',  # Text between asterisks
            r'Disclaimer:.*?(?=\n|$)',
            r'Please consult.*?(?=\n|$)',
            r'I am an AI.*?(?=\n|$)',
            r'This information is for.*?(?=\n|$)'
        ]
        
        cleaned = text
        for pattern in disclaimer_patterns:
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE | re.DOTALL)
        
        # Remove markdown formatting
        cleaned = re.sub(r'\*\*([^*]+)\*\*', r'\1', cleaned)  # Bold
        cleaned = re.sub(r'\*([^*]+)\*', r'\1', cleaned)      # Italic
        cleaned = re.sub(r'#+\s*', '', cleaned)               # Headers
        cleaned = re.sub(r'^\s*\*\s+', '', cleaned, flags=re.MULTILINE)  # Bullet points
        
        # Clean up whitespace
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        return cleaned
    
    def _calculate_medical_concept_match(self, generated: str, expected: str) -> float:
        """Calculate medical concept matching score"""
        # Medical concept keywords that indicate understanding
        medical_concepts = [
            'polycystic ovary syndrome', 'pcos', 'irregular periods', 'hirsutism', 
            'weight gain', 'acne', 'insulin resistance', 'ovulation', 'androgens',
            'menstrual', 'hormonal', 'symptoms', 'condition', 'disorder'
        ]
        
        generated_lower = generated.lower()
        expected_lower = expected.lower()
        
        # Count concept matches
        expected_concepts = [concept for concept in medical_concepts if concept in expected_lower]
        if not expected_concepts:
            return 1.0  # No specific concepts to match
        
        matched_concepts = [concept for concept in expected_concepts if concept in generated_lower]
        concept_coverage = len(matched_concepts) / len(expected_concepts)
        
        # Bonus for comprehensive coverage
        total_concepts_in_generated = sum(1 for concept in medical_concepts if concept in generated_lower)
        completeness_bonus = min(0.2, total_concepts_in_generated * 0.02)
        
        return min(1.0, concept_coverage + completeness_bonus)
    
    def _calculate_structure_score(self, generated: str, expected: str) -> float:
        """Calculate structure and completeness score"""
        # Check for appropriate medical response structure
        structure_elements = {
            'medical_disclaimer': any(phrase in generated.lower() for phrase in [
                'consult', 'healthcare provider', 'medical advice', 'doctor'
            ]),
            'clear_explanation': len(generated.split('.')) >= 2,  # Multiple sentences
            'appropriate_length': 50 <= len(generated.split()) <= 500,  # Reasonable length
            'professional_tone': not any(phrase in generated.lower() for phrase in [
                'i think', 'maybe', 'probably', 'not sure'
            ])
        }
        
        structure_score = sum(structure_elements.values()) / len(structure_elements)
        return structure_score
    
    def _calculate_answer_relevancy(self, query: str, answer: str) -> float:
        """Calculate improved answer relevancy score"""
        try:
            # Extract key content from answer (remove disclaimers, formatting)
            answer_content = self._extract_key_medical_content(answer)
            
            # Extract key terms from query
            query_terms = self._extract_query_keywords(query)
            answer_terms = set(answer_content.lower().split())
            
            if not query_terms:
                return 1.0
            
            # 1. Direct keyword matching (50%)
            direct_matches = len(query_terms.intersection(answer_terms))
            keyword_score = direct_matches / len(query_terms)
            
            # 2. Semantic relevance (30%)
            semantic_score = self._calculate_semantic_relevance(query, answer_content)
            
            # 3. Medical context appropriateness (20%)
            context_score = self._calculate_medical_context_relevance(query, answer)
            
            # Weighted final score
            relevancy_score = (keyword_score * 0.5) + (semantic_score * 0.3) + (context_score * 0.2)
            
            return min(1.0, relevancy_score)
            
        except Exception as e:
            logger.debug(f"Error in answer relevancy calculation: {e}")
            return 0.0
    
    def _extract_query_keywords(self, query: str) -> set:
        """Extract meaningful keywords from query"""
        import re
        
        # Remove stop words and extract meaningful terms
        stop_words = {'what', 'are', 'the', 'is', 'of', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'with', 'by'}
        
        # Clean and tokenize
        cleaned_query = re.sub(r'[^\w\s]', ' ', query.lower())
        terms = [term for term in cleaned_query.split() if term not in stop_words and len(term) > 2]
        
        return set(terms)
    
    def _calculate_semantic_relevance(self, query: str, answer: str) -> float:
        """Calculate semantic relevance between query and answer"""
        # Check for medical topic consistency
        medical_topics = {
            'symptoms': ['symptom', 'sign', 'indication', 'manifestation'],
            'conditions': ['condition', 'disorder', 'syndrome', 'disease'],
            'drugs': ['medication', 'drug', 'medicine', 'treatment'],
            'menstrual': ['menstrual', 'period', 'cycle', 'ovulation']
        }
        
        query_lower = query.lower()
        answer_lower = answer.lower()
        
        # Find query topic
        query_topics = []
        for topic, keywords in medical_topics.items():
            if any(keyword in query_lower for keyword in keywords):
                query_topics.append(topic)
        
        if not query_topics:
            return 0.8  # Default high score for general medical queries
        
        # Check if answer addresses the same topics
        answer_topics = []
        for topic, keywords in medical_topics.items():
            if any(keyword in answer_lower for keyword in keywords):
                answer_topics.append(topic)
        
        if not answer_topics:
            return 0.3  # Low score if no medical topics in answer
        
        # Calculate topic overlap
        topic_overlap = len(set(query_topics).intersection(set(answer_topics))) / len(query_topics)
        return topic_overlap
    
    def _calculate_medical_context_relevance(self, query: str, answer: str) -> float:
        """Calculate medical context appropriateness"""
        context_indicators = {
            'question_type_match': self._check_question_type_match(query, answer),
            'medical_appropriateness': self._check_medical_appropriateness(answer),
            'comprehensive_response': len(answer.split()) >= 30,  # Adequate detail
            'structured_response': '.' in answer and len(answer.split('.')) >= 2
        }
        
        return sum(context_indicators.values()) / len(context_indicators)
    
    def _check_question_type_match(self, query: str, answer: str) -> bool:
        """Check if answer type matches question type"""
        query_lower = query.lower()
        answer_lower = answer.lower()
        
        question_patterns = {
            'what_are_symptoms': ('what are', ['symptom', 'sign', 'indication']),
            'how_does_affect': ('how does', ['affect', 'impact', 'influence']),
            'is_safe': ('is', ['safe', 'risk', 'concern']),
            'can_cause': ('can', ['cause', 'lead to', 'result in'])
        }
        
        for pattern_name, (trigger, response_keywords) in question_patterns.items():
            if trigger in query_lower:
                return any(keyword in answer_lower for keyword in response_keywords)
        
        return True  # Default to true for other question types
    
    def _check_medical_appropriateness(self, answer: str) -> bool:
        """Check if answer maintains medical appropriateness"""
        answer_lower = answer.lower()
        
        # Check for appropriate medical disclaimers
        has_disclaimer = any(phrase in answer_lower for phrase in [
            'consult', 'healthcare provider', 'medical advice', 'doctor'
        ])
        
        # Check for professional language
        has_professional_language = any(phrase in answer_lower for phrase in [
            'medical condition', 'symptoms', 'treatment', 'diagnosis'
        ])
        
        # Check against inappropriate language
        has_inappropriate = any(phrase in answer_lower for phrase in [
            'definitely', 'always', 'never', 'cure', 'guaranteed'
        ])
        
        return has_disclaimer and has_professional_language and not has_inappropriate
    
    def _calculate_faithfulness(self, eval_result: EvaluationResult) -> float:
        """Calculate improved faithfulness score"""
        try:
            if not eval_result.retrieved_contexts or not eval_result.generated_answer:
                return 0.0
            
            contexts_text = ' '.join([ctx.get('document', '') for ctx in eval_result.retrieved_contexts])
            if not contexts_text:
                return 0.0
            
            # Extract key medical facts from contexts
            context_facts = self._extract_medical_facts(contexts_text)
            answer_facts = self._extract_medical_facts(eval_result.generated_answer)
            
            if not context_facts:
                return 1.0  # No context facts to contradict
            
            # Check for contradiction or hallucination
            contradictions = 0
            supported_facts = 0
            
            for answer_fact in answer_facts:
                if self._contradicts_context(answer_fact, context_facts):
                    contradictions += 1
                elif self._supports_context(answer_fact, context_facts):
                    supported_facts += 1
            
            # Calculate faithfulness: high if no contradictions and some support
            if contradictions > 0:
                faithfulness = max(0.0, 1.0 - (contradictions / len(answer_facts)))
            else:
                # Reward support from context
                support_ratio = supported_facts / max(1, len(context_facts))
                faithfulness = min(1.0, 0.7 + support_ratio * 0.3)
            
            return faithfulness
            
        except Exception as e:
            logger.debug(f"Error calculating faithfulness: {e}")
            return 0.5  # Default neutral score
    
    def _estimate_context_recall(self, eval_result: EvaluationResult) -> float:
        """Estimate context recall without ground truth"""
        try:
            if not eval_result.retrieved_contexts:
                return 0.0
            
            # Estimate based on drug coverage and query answering
            query_drugs = eval_result.ml_analysis.get('extracted_drugs', [])
            
            # Check if retrieved contexts cover the queried drugs
            drug_coverage = 0
            if query_drugs:
                for drug in query_drugs:
                    for context in eval_result.retrieved_contexts:
                        if drug.lower() in context.get('document', '').lower():
                            drug_coverage += 1
                            break
                drug_coverage = drug_coverage / len(query_drugs)
            else:
                drug_coverage = 1.0  # No drugs to cover
            
            # Check context diversity (different case types)
            context_diversity = min(1.0, len(eval_result.retrieved_contexts) / 10.0)
            
            # Estimate recall as combination of coverage and diversity
            estimated_recall = (drug_coverage * 0.7) + (context_diversity * 0.3)
            
            return min(1.0, estimated_recall)
            
        except Exception as e:
            logger.debug(f"Error estimating context recall: {e}")
            return 0.0
    
    def _extract_medical_facts(self, text: str) -> List[str]:
        """Extract key medical facts from text"""
        import re
        
        # Simple fact extraction - look for medical statements
        facts = []
        sentences = re.split(r'[.!?]+', text.lower())
        
        medical_keywords = [
            'risk', 'cause', 'symptom', 'effect', 'medication', 'drug', 
            'menstrual', 'period', 'cycle', 'bleeding', 'irregular'
        ]
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 10 and any(keyword in sentence for keyword in medical_keywords):
                facts.append(sentence)
        
        return facts[:10]  # Limit to top 10 facts
    
    def _contradicts_context(self, answer_fact: str, context_facts: List[str]) -> bool:
        """Check if answer fact contradicts context"""
        # Simple contradiction detection
        contradiction_pairs = [
            ('no risk', 'high risk'), ('low risk', 'high risk'),
            ('does not cause', 'causes'), ('safe', 'dangerous'),
            ('no effect', 'significant effect')
        ]
        
        for context_fact in context_facts:
            for neg, pos in contradiction_pairs:
                if (neg in answer_fact and pos in context_fact) or \
                   (pos in answer_fact and neg in context_fact):
                    return True
        
        return False
    
    def _supports_context(self, answer_fact: str, context_facts: List[str]) -> bool:
        """Check if answer fact is supported by context"""
        # Simple support detection - shared medical terms
        answer_terms = set(answer_fact.split())
        
        for context_fact in context_facts:
            context_terms = set(context_fact.split())
            overlap = len(answer_terms.intersection(context_terms))
            if overlap >= 3:  # Significant overlap
                return True
        
        return False

if __name__ == "__main__":
    # Example usage
    evaluator = RAGEvaluator()
    
    if evaluator.initialize_system():
        print("✅ RAG Evaluation System initialized successfully!")
        print("Ready to evaluate queries...")
    else:
        print("❌ Failed to initialize evaluation system")