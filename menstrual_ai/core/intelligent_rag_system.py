#!/usr/bin/env python3
"""
Intelligent RAG System for Menstrual Health Analysis
===================================================

Comprehensive RAG system that combines:
- BioBERT vector search on existing database
- ML risk assessment
- Query intelligence and classification
- Medical logic engine
- Smart response generation
"""

import numpy as np
from .faiss_vector_store import FAISSVectorStore
from typing import List, Dict, Any, Optional
from enum import Enum
from dataclasses import dataclass
import logging
import requests
from datetime import datetime

# Import our components
from .menstrual_risk_predictor import MenstrualRiskPredictor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QueryType(Enum):
    """Simple query classification for processing decisions"""
    SPECIFIC_MEDICAL = "specific_medical"  # Has drugs, symptoms, or demographics
    GENERAL_INFO = "general_info"  # General "what is" type questions

@dataclass
class QueryClassification:
    """Classification result for a user query"""
    query_type: QueryType
    confidence: float
    keywords: List[str]
    extracted_drugs: List[str]
    extracted_symptoms: List[str]
    extracted_demographics: List[str] = None
    
    def __post_init__(self):
        # Initialize extracted_demographics if None
        if self.extracted_demographics is None:
            self.extracted_demographics = []

@dataclass
class MedicalAnalysis:
    """Medical logic analysis result"""
    contraindications: List[str]
    drug_interactions: List[str]
    demographic_factors: List[str]
    severity_assessment: str
    clinical_relevance: float

@dataclass
class SmartResponse:
    """Intelligent response with supporting evidence"""
    primary_answer: str
    supporting_evidence: List[str]
    limitations: List[str]
    follow_up_suggestions: List[str]
    response_metadata: Dict[str, Any]

@dataclass
class SystemCapabilities:
    """System capabilities status"""
    query_intelligence: bool = False
    medical_logic: bool = False
    ml_risk_assessment: bool = False
    smart_responses: bool = False
    data_loaded: bool = False
    vector_db_ready: bool = False
    models_trained: bool = False

@dataclass
class IntelligentAnalysis:
    """Complete intelligent analysis result"""
    query_classification: QueryClassification
    medical_analysis: Optional[MedicalAnalysis]
    risk_assessment: Optional[List[Dict]]
    smart_response: SmartResponse
    processing_metadata: Dict[str, Any]

class IntelligentRAGSystem:
    """Comprehensive intelligent RAG system for menstrual health analysis"""
    
    def __init__(self, 
                 model_name: str = "gemma3:1b",
                 embedding_model: str = "biobert",
                 use_biobert: bool = True,
                 enable_ml_risk: bool = True,
                 ml_models_path: str = "models/"):
        """Initialize the intelligent RAG system"""
        
        self.model_name = model_name
        self.embedding_model = embedding_model
        self.use_biobert = use_biobert
        self.enable_ml_risk = enable_ml_risk
        self.ml_models_path = ml_models_path
        
        # System components
        self.vector_store = None
        self.ml_predictor = None
        self.capabilities = SystemCapabilities()
        
        # Medical knowledge bases
        self.symptom_patterns = {}
        
        logger.info("Intelligent RAG System initialized")
    
    def initialize_system(self) -> bool:
        """Initialize all system components using existing resources"""
        try:
            logger.info("Initializing Intelligent RAG System...")
            
            # Connect to existing vector database
            if not self._connect_to_faiss_db():
                return False
            self.capabilities.vector_db_ready = True
            self.capabilities.data_loaded = True
            
            # ML risk predictor handled by unified system
            # Skip ML predictor initialization in RAG system
            logger.info("ML risk assessment handled by unified system")
            
            # Initialize medical knowledge components
            self._initialize_medical_knowledge()
            self.capabilities.medical_logic = True
            self.capabilities.query_intelligence = True
            self.capabilities.smart_responses = True
            
            logger.info("✅ Intelligent RAG System ready!")
            return True
            
        except Exception as e:
            logger.error(f"System initialization failed: {e}")
            return False
    
    def _connect_to_faiss_db(self) -> bool:
        """Connect to FAISS vector database"""
        try:
            logger.info("Connecting to FAISS vector database...")
            
            # Initialize FAISS vector store
            self.vector_store = FAISSVectorStore(index_path="data/FAISS")
            
            # Load the index
            if not self.vector_store.load_index():
                logger.error("Failed to load FAISS index")
                return False
            
            # Get statistics
            stats = self.vector_store.get_stats()
            logger.info(f"✅ Connected to FAISS database: {stats['total_vectors']} embeddings")
            logger.info(f"Vector dimension: {stats['vector_dimension']}, Documents: {stats['total_documents']}")
            
            return True
            
        except Exception as e:
            logger.error(f"FAISS database connection failed: {e}")
            return False
    
    def _initialize_ml_predictor(self) -> bool:
        """Initialize ML risk predictor"""
        try:
            self.ml_predictor = MenstrualRiskPredictor(self.ml_models_path)
            logger.info("✅ ML risk predictor initialized")
            return True
        except Exception as e:
            logger.warning(f"ML predictor initialization failed: {e}")
            return False
    
    def _initialize_medical_knowledge(self):
        """Initialize medical knowledge bases"""
        # Symptom patterns for classification
        self.symptom_patterns = {
            'irregular_bleeding': ['irregular', 'spotting', 'breakthrough bleeding'],
            'amenorrhea': ['no period', 'missed period', 'amenorrhea'],
            'heavy_bleeding': ['heavy', 'flooding', 'excessive bleeding'],
            'painful_periods': ['cramps', 'pain', 'dysmenorrhea']
        }
    
    def classify_query(self, question: str) -> QueryClassification:
        """Classify user query to determine processing approach"""
        question_lower = question.lower()
        
        # Extract drugs using existing RxNorm system
        extracted_drugs = self._extract_drugs_from_query(question)
        
        # Extract symptoms mentioned
        extracted_symptoms = []
        for symptom, patterns in self.symptom_patterns.items():
            for pattern in patterns:
                if pattern in question_lower:
                    extracted_symptoms.append(symptom)
        
        # Extract demographics using existing system
        extracted_demographics = self._extract_demographics_from_query(question)
        
        # Convert demographics dict to list for compatibility
        demographics_list = []
        if extracted_demographics.get('age'):
            demographics_list.append('age')
        if extracted_demographics.get('age_group'):
            demographics_list.append('age_group')
        
        # Determine query type and confidence - simplified logic
        if (extracted_drugs or extracted_symptoms or demographics_list or 
            any(word in question_lower for word in ['risk', 'interaction', 'side effect', 'affect'])):
            query_type = QueryType.SPECIFIC_MEDICAL
            confidence = 0.8
        elif any(phrase in question_lower for phrase in ['what is', 'how does', 'explain', 'definition', 'work', 'function']):
            query_type = QueryType.GENERAL_INFO
            confidence = 0.7
        else:
            # Default to specific medical for safety
            query_type = QueryType.SPECIFIC_MEDICAL
            confidence = 0.6
        
        # Extract keywords
        medical_keywords = ['menstrual', 'period', 'cycle', 'bleeding', 'contraception']
        keywords = [word for word in medical_keywords if word in question_lower]
        
        # Add the actual query words for better analysis
        import re
        query_words = re.findall(r'\b\w+\b', question_lower)
        keywords.extend(query_words[:10])  # Add first 10 words for context
        
        return QueryClassification(
            query_type=query_type,
            confidence=confidence,
            keywords=keywords,
            extracted_drugs=extracted_drugs,
            extracted_symptoms=extracted_symptoms,
            extracted_demographics=demographics_list
        )
    
    def perform_vector_search(self, query: str, n_results: int = 10) -> List[Dict]:
        """Perform hybrid search: keyword-based + vector search for better drug-specific retrieval"""
        try:
            # Check if vector store is available
            if not self.vector_store or not self.vector_store.is_loaded:
                logger.error("FAISS vector store not available")
                return []
            
            # Step 1: Extract drugs and demographics from query
            extracted_drugs = self._extract_drugs_from_query(query)
            extracted_demographics = self._extract_demographics_from_query(query)
            
            logger.info(f"Extracted drugs: {extracted_drugs}")
            logger.info(f"Extracted demographics: {extracted_demographics}")
            
            # Step 2: Keyword-based search for exact drug matches
            keyword_cases = self._keyword_search(extracted_drugs, extracted_demographics, n_results * 2)
            
            # Step 3: Semantic vector search for broader context
            semantic_cases = self._semantic_search(query, n_results * 2)
            
            # Step 4: Combine and rank results
            combined_cases = self._combine_and_rank_results(keyword_cases, semantic_cases, extracted_drugs, extracted_demographics)
            
            return combined_cases[:n_results]
            
        except Exception as e:
            logger.error(f"Hybrid search failed: {e}")
            # Fallback to basic semantic search
            return self._semantic_search(query, n_results)
    
    def _extract_drugs_from_query(self, query: str) -> List[str]:
        """Extract drug names from query using RxNorm dataset"""
        # Initialize RxNorm mapper only once
        if not hasattr(self, '_rxnorm_mapper'):
            from .rxnorm_drug_mapper import RxNormDrugMapper
            logger.info("Loading RxNorm drug mapper...")
            self._rxnorm_mapper = RxNormDrugMapper()
            logger.info("RxNorm drug mapper loaded")
        
        # Extract drugs using RxNorm
        drugs = self._rxnorm_mapper.extract_drugs_from_text(query)
        
        # Also check for generic terms that might not be in RxNorm
        query_upper = query.upper()
        generic_terms = ['ANTIDEPRESSANT', 'SSRI', 'IUD', 'HORMONE THERAPY', 'PAIN MEDICATION',
                        'BIRTH CONTROL', 'CONTRACEPTIVE', 'THE PILL']
        
        for term in generic_terms:
            if term in query_upper and term not in drugs:
                drugs.append(term)
        
        return drugs
    
    def _extract_demographics_from_query(self, query: str) -> Dict[str, any]:
        """Extract demographic information from query"""
        demographics = {}
        query_lower = query.lower()
        
        # Extract age
        import re
        age_patterns = [
            r'(?:age|aged|i am|i\'m)\s*(\d{1,2})',
            r'(\d{1,2})\s*(?:years?\s*old|y\.?o\.?)',
            r'(\d{1,2})\s*year',
        ]
        
        for pattern in age_patterns:
            match = re.search(pattern, query_lower)
            if match:
                age = int(match.group(1))
                if 10 <= age <= 100:
                    demographics['age'] = age
                    break
        
        # Extract age groups
        age_group_terms = {
            'teen': '18-24', 'teenager': '18-24', 'young': '18-24',
            'twenties': '25-34', '20s': '25-34',
            'thirties': '35-44', '30s': '35-44', 'middle': '35-44',
            'forties': '45-54', '40s': '45-54',
            'fifties': '55-64', '50s': '55-64', 'older': '55-64'
        }
        
        for term, age_group in age_group_terms.items():
            if term in query_lower:
                demographics['age_group'] = age_group
                break
        
        return demographics
    
    def _keyword_search(self, drugs: List[str], demographics: Dict, max_results: int) -> List[Dict]:
        """Perform exact keyword search for drug and demographic matches"""
        keyword_cases = []
        
        if not drugs and not demographics:
            return keyword_cases
        
        # Search through all documents for exact matches
        for i, doc in enumerate(self.vector_store.documents):
            doc_upper = doc.upper()
            doc_lower = doc.lower()
            
            # Check for menstrual relevance first
            is_menstrual = any(keyword in doc_lower for keyword in [
                'menstrual', 'menstruation', 'period', 'cycle', 'bleeding', 
                'irregular', 'amenorrhea', 'dysmenorrhea', 'spotting'
            ])
            
            if not is_menstrual:
                continue
            
            score = 0
            matched_drugs = []
            matched_demographics = []
            
            # Check for drug matches using RxNorm variations
            for drug in drugs:
                drug_found = False
                
                # Get drug variations from RxNorm
                if hasattr(self, '_rxnorm_mapper'):
                    variations = self._rxnorm_mapper.get_drug_variations(drug)
                    # Check if any variation is in the document
                    for variation in variations:
                        if variation.upper() in doc_upper:
                            drug_found = True
                            break
                else:
                    # Fallback: direct match
                    if drug.upper() in doc_upper:
                        drug_found = True
                
                if drug_found:
                    score += 10  # High score for exact drug match
                    matched_drugs.append(drug)
            
            # Check for demographic matches
            if demographics.get('age'):
                age = demographics['age']
                # Look for similar ages (±5 years)
                age_patterns = [f'aged {a}' for a in range(age-5, age+6)]
                if any(pattern in doc_lower for pattern in age_patterns):
                    score += 5
                    matched_demographics.append(f'age_{age}')
            
            if demographics.get('age_group'):
                age_group = demographics['age_group']
                if age_group in doc:
                    score += 3
                    matched_demographics.append(f'age_group_{age_group}')
            
            # Only include if we found at least one match
            if score > 0:
                keyword_cases.append({
                    'document': doc,
                    'similarity': min(0.95, 0.5 + score * 0.05),  # Convert score to similarity
                    'distance': max(1.0, 100 - score * 10),  # Convert to distance
                    'index': i,
                    'match_type': 'keyword',
                    'matched_drugs': matched_drugs,
                    'matched_demographics': matched_demographics,
                    'keyword_score': score
                })
        
        # Sort by score and return top results
        keyword_cases.sort(key=lambda x: x['keyword_score'], reverse=True)
        logger.info(f"Keyword search found {len(keyword_cases)} drug/demographic matches")
        return keyword_cases[:max_results]
    
    def _semantic_search(self, query: str, max_results: int) -> List[Dict]:
        """Perform semantic vector search using BioBERT"""
        try:
            # Initialize BioBERT model only once per session
            if not hasattr(self, '_biobert_model'):
                logger.info("Loading BioBERT model for search...")
                from sentence_transformers import SentenceTransformer
                self._biobert_model = SentenceTransformer('dmis-lab/biobert-v1.1')
                logger.info("BioBERT model loaded for search")
            
            # Enhanced query for better matching
            enhanced_query = f"menstrual period irregular bleeding {query}"
            query_embedding = self._biobert_model.encode([enhanced_query])[0]
            
            # Search using FAISS
            results = self.vector_store.search(
                query_embedding=query_embedding,
                n_results=max_results * 2,
                return_distances=True
            )
            
            # Filter for menstrual relevance
            semantic_cases = []
            for result in results:
                doc = result['document']
                doc_lower = doc.lower()
                
                # Check for menstrual relevance
                is_relevant = any(keyword in doc_lower for keyword in [
                    'menstrual', 'menstruation', 'period', 'cycle', 'bleeding', 
                    'irregular', 'amenorrhea', 'dysmenorrhea', 'spotting'
                ])
                
                if is_relevant:
                    semantic_cases.append({
                        'document': doc,
                        'similarity': result['similarity'],
                        'distance': result['distance'],
                        'index': result.get('index', -1),
                        'match_type': 'semantic'
                    })
            
            logger.info(f"Semantic search found {len(semantic_cases)} relevant cases")
            return semantic_cases[:max_results]
            
        except Exception as e:
            logger.error(f"Semantic search failed: {e}")
            return []
    
    def _combine_and_rank_results(self, keyword_cases: List[Dict], semantic_cases: List[Dict], 
                                 drugs: List[str], demographics: Dict) -> List[Dict]:
        """Combine keyword and semantic results with intelligent ranking"""
        
        # Create a combined list with priority scoring
        all_cases = []
        seen_indices = set()
        
        # Add keyword cases first (highest priority)
        for case in keyword_cases:
            case['final_score'] = case.get('keyword_score', 0) + case['similarity']
            case['priority'] = 'high'  # Drug/demographic specific
            all_cases.append(case)
            seen_indices.add(case['index'])
        
        # Add semantic cases that weren't already found by keyword search
        for case in semantic_cases:
            if case['index'] not in seen_indices:
                case['final_score'] = case['similarity']
                case['priority'] = 'medium'  # Semantically relevant
                all_cases.append(case)
                seen_indices.add(case['index'])
        
        # Sort by priority and score
        priority_order = {'high': 3, 'medium': 2, 'low': 1}
        all_cases.sort(key=lambda x: (priority_order.get(x.get('priority', 'low'), 1), 
                                     x.get('final_score', 0)), reverse=True)
        
        logger.info(f"Combined search: {len(keyword_cases)} keyword + {len(semantic_cases)} semantic = {len(all_cases)} total cases")
        
        return all_cases
    
    def perform_medical_analysis(self, classification: QueryClassification, 
                                cases: List[Dict]) -> Optional[MedicalAnalysis]:
        """Perform medical logic analysis"""
        try:
            contraindications = []
            drug_interactions = []
            demographic_factors = []
            
            # Basic analysis based on extracted drugs (using RxNorm data)
            if classification.extracted_drugs:
                drug_interactions.append(
                    f"Medications detected: {', '.join(classification.extracted_drugs)}. "
                    "Please consult healthcare provider about potential interactions with menstrual cycle."
                )
            
            # Analyze multiple drug interactions
            if len(classification.extracted_drugs) > 1:
                drug_interactions.append(
                    f"Multiple medications detected: {', '.join(classification.extracted_drugs)}. "
                    "Monitor for compound effects on menstrual cycle."
                )
            
            # Analyze demographics
            if classification.extracted_demographics:
                demographic_factors.extend([
                    f"Demographic factors considered: {', '.join(classification.extracted_demographics)}"
                ])
            
            # Determine severity
            if classification.extracted_drugs and len(classification.extracted_drugs) > 1:
                severity = "HIGH"
            elif classification.extracted_drugs:
                severity = "MODERATE"
            else:
                severity = "LOW"
            
            # Clinical relevance based on case similarity
            avg_similarity = np.mean([case['similarity'] for case in cases]) if cases else 0.0
            clinical_relevance = min(avg_similarity * 1.2, 1.0)  # Boost and cap at 1.0
            
            return MedicalAnalysis(
                contraindications=list(set(contraindications)),
                drug_interactions=drug_interactions,
                demographic_factors=demographic_factors,
                severity_assessment=severity,
                clinical_relevance=clinical_relevance
            )
            
        except Exception as e:
            logger.error(f"Medical analysis failed: {e}")
            return None
    
    def generate_llm_response(self, question: str, context: str, cases: List[Dict] = None, 
                            medical_analysis: Optional[MedicalAnalysis] = None) -> str:
        """Generate LLM response using Ollama with integrated evidence"""
        try:
            # Build comprehensive prompt with all available information
            prompt_parts = [
                "You are an expert in menstrual health and medication interactions.",
                "Provide a clear, evidence-based response that integrates all available information.",
                "",
                f"Question: {question}",
            ]
            
            # Add context if available
            if context:
                prompt_parts.extend([
                    "",
                    "Available Evidence and Data:",
                    context
                ])
            
            # Add instructions
            prompt_parts.extend([
                "",
                "Instructions:",
                "1. Provide a comprehensive response that directly answers the question",
                "2. Integrate relevant evidence from the medical cases and analysis into your response naturally",
                "3. If citing specific cases, reference them as 'studies show' or 'research indicates' rather than 'case 1, case 2'",
                "4. Include appropriate medical disclaimers and limitations",
                "5. Suggest follow-up actions when appropriate",
                "6. Be specific about contraindications, interactions, or risks when relevant",
                "7. If limited evidence is available, acknowledge this clearly",
                "",
                "Response:"
            ])
            
            full_prompt = "\n".join(prompt_parts)
            
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": full_prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "max_tokens": 1200,
                        "top_p": 0.9
                    }
                },
                timeout=120
            )
            
            if response.status_code == 200:
                ai_response = response.json().get('response', '').strip()
                
                # Add risk assessment if available
                if medical_analysis and hasattr(medical_analysis, 'risk_score'):
                    risk_text = self._format_risk_assessment(medical_analysis.risk_score)
                    if risk_text:
                        ai_response += f"\n\n{risk_text}"
                
                return ai_response
            else:
                logger.warning(f"LLM API call failed: {response.status_code}")
                return ""
                
        except Exception as e:
            logger.warning(f"LLM response generation failed: {e}")
            return ""
    
    def _format_risk_assessment(self, risk_score: float) -> str:
        """Format risk assessment for integration into response"""
        if risk_score is None:
            return ""
        
        if risk_score >= 0.7:
            risk_level = "high"
            advice = "immediate medical consultation is strongly recommended"
        elif risk_score >= 0.4:
            risk_level = "moderate"
            advice = "monitoring and consultation with a healthcare provider is advisable"
        else:
            risk_level = "low"
            advice = "normal monitoring is sufficient"
        
        return f"**Risk Assessment:** Based on the available information, this presents a {risk_level} risk level (score: {risk_score:.2f}), and {advice}."
    
    def generate_smart_response(self, question: str, classification: QueryClassification,
                              cases: List[Dict], medical_analysis: Optional[MedicalAnalysis]) -> SmartResponse:
        """Generate intelligent response with evidence and recommendations"""
        
        # Prepare enhanced context from cases and medical analysis
        context = self._prepare_enhanced_context(cases, medical_analysis, classification)
        
        # Generate LLM response with integrated evidence
        llm_response = self.generate_llm_response(question, context, cases, medical_analysis)
        
        # Generate limitations based on data quality
        limitations = []
        if classification.confidence < 0.7:
            limitations.append("Query classification confidence is moderate - results may be incomplete")
        if not cases and (classification.extracted_drugs or classification.extracted_demographics):
            limitations.append("Limited relevant cases found in database for this specific query")
        if not llm_response:
            limitations.append("AI response generation unavailable - showing analysis only")
        
        # Generate follow-up suggestions
        follow_up_suggestions = []
        if classification.extracted_drugs:
            follow_up_suggestions.append("Consult healthcare provider about medication interactions")
        if classification.query_type == QueryType.GENERAL_INFO and not classification.extracted_drugs:
            follow_up_suggestions.append("For personalized advice, consider including your age, medical history, or current medications")
        
        # Use LLM response or fallback
        primary_answer = llm_response if llm_response else self._generate_fallback_response(
            classification, cases, medical_analysis
        )
        
        return SmartResponse(
            primary_answer=primary_answer,
            supporting_evidence=[],  # Evidence now integrated into primary_answer
            limitations=limitations,
            follow_up_suggestions=follow_up_suggestions,
            response_metadata={
                "llm_used": bool(llm_response),
                "cases_found": len(cases),
                "query_confidence": classification.confidence,
                "vector_search_used": len(cases) > 0
            }
        )
    
    def _prepare_enhanced_context(self, cases: List[Dict], medical_analysis: Optional[MedicalAnalysis], 
                                classification: QueryClassification) -> str:
        """Prepare comprehensive context for LLM including cases and medical analysis"""
        context_parts = []
        
        # Add relevant medical cases
        if cases:
            context_parts.append("=== RELEVANT MEDICAL CASES FROM DATABASE ===")
            high_similarity_cases = [c for c in cases if c['similarity'] > 0.8]
            medium_similarity_cases = [c for c in cases if 0.6 <= c['similarity'] <= 0.8]
            
            if high_similarity_cases:
                context_parts.append("High relevance cases:")
                for i, case in enumerate(high_similarity_cases[:3], 1):
                    context_parts.append(f"{i}. {case['document'][:300]}... (similarity: {case['similarity']:.2f})")
            
            if medium_similarity_cases:
                context_parts.append("\nModerate relevance cases:")
                for i, case in enumerate(medium_similarity_cases[:2], 1):
                    context_parts.append(f"{i}. {case['document'][:200]}... (similarity: {case['similarity']:.2f})")
        
        # Add medical analysis if available
        if medical_analysis:
            context_parts.append("\n=== MEDICAL ANALYSIS ===")
            if medical_analysis.contraindications:
                context_parts.append(f"Contraindications: {', '.join(medical_analysis.contraindications[:3])}")
            if medical_analysis.drug_interactions:
                context_parts.append(f"Drug interactions: {', '.join(medical_analysis.drug_interactions[:3])}")
            if hasattr(medical_analysis, 'side_effects') and medical_analysis.side_effects:
                context_parts.append(f"Side effects: {', '.join(medical_analysis.side_effects[:3])}")
        
        # Add query analysis
        if classification.extracted_drugs or classification.extracted_demographics:
            context_parts.append("\n=== QUERY ANALYSIS ===")
            if classification.extracted_drugs:
                context_parts.append(f"Medications mentioned: {', '.join(classification.extracted_drugs)}")
            if classification.extracted_demographics:
                context_parts.append(f"Demographics: {', '.join(classification.extracted_demographics)}")
        
        return "\n".join(context_parts) if context_parts else ""
    
    def _generate_fallback_response(self, classification: QueryClassification,
                                  cases: List[Dict], medical_analysis: Optional[MedicalAnalysis]) -> str:
        """Generate fallback response when LLM is unavailable"""
        
        response = f"Based on analysis of your query about {', '.join(classification.keywords)}:\n\n"
        
        if classification.extracted_drugs:
            response += f"**Medications identified:** {', '.join(classification.extracted_drugs)}\n\n"
        
        if medical_analysis and medical_analysis.contraindications:
            response += "**Key considerations:**\n"
            for contraindication in medical_analysis.contraindications[:3]:
                response += f"• {contraindication}\n"
            response += "\n"
        
        if cases:
            response += f"**Database analysis:** Found {len(cases)} relevant medical cases "
            avg_similarity = np.mean([case['similarity'] for case in cases])
            response += f"(average relevance: {avg_similarity:.1%})\n\n"
        
        response += "**Recommendation:** Consult with your healthcare provider for personalized medical advice."
        
        return response
    
    def intelligent_query(self, question: str, 
                         n_results: int = 10,
                         enable_ml_analysis: bool = True) -> IntelligentAnalysis:
        """Process an intelligent query with full analysis pipeline"""
        
        start_time = datetime.now()
        components_used = []
        
        try:
            # Step 1: Classify query
            classification = self.classify_query(question)
            components_used.append("query_classification")
            
            # Step 2: Conditional vector search - only if query contains specific medical content
            cases = []
            vector_search_reason = "skipped"
            
            if self._should_perform_vector_search(classification):
                cases = self.perform_vector_search(question, n_results)
                components_used.append("vector_search")
                vector_search_reason = "performed"
                logger.info(f"Vector search performed: found {len(cases)} cases")
            else:
                logger.info("Vector search skipped - query appears to be general information request")
                vector_search_reason = "skipped_general_query"
            
            # Step 3: Medical analysis
            medical_analysis = None
            if self.capabilities.medical_logic:
                medical_analysis = self.perform_medical_analysis(classification, cases)
                components_used.append("medical_analysis")
            
            # Step 4: ML risk assessment
            risk_assessment = None
            if enable_ml_analysis and self.capabilities.ml_risk_assessment:
                try:
                    ml_result = self.ml_predictor.analyze_query(question)
                    if ml_result.get('drugs_found'):
                        risk_assessment = [ml_result]  # Wrap in list for consistency
                        components_used.append("ml_risk_assessment")
                except Exception as e:
                    logger.warning(f"ML risk assessment failed: {e}")
            
            # Step 5: Generate smart response
            smart_response = self.generate_smart_response(
                question, classification, cases, medical_analysis
            )
            components_used.append("smart_response")
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return IntelligentAnalysis(
                query_classification=classification,
                medical_analysis=medical_analysis,
                risk_assessment=risk_assessment,
                smart_response=smart_response,
                processing_metadata={
                    "processing_time": processing_time,
                    "components_used": components_used,
                    "vector_search_results": len(cases),
                    "vector_search_reason": vector_search_reason,
                    "timestamp": start_time.isoformat()
                }
            )
            
        except Exception as e:
            logger.error(f"Intelligent query processing failed: {e}")
            # Return error response
            error_response = SmartResponse(
                primary_answer=f"Analysis failed due to technical error: {str(e)}",
                supporting_evidence=[],
                limitations=["System error occurred during processing"],
                follow_up_suggestions=["Please try rephrasing your question"],
                response_metadata={"error": True}
            )
            
            return IntelligentAnalysis(
                query_classification=QueryClassification(
                    query_type=QueryType.SPECIFIC_MEDICAL,
                    confidence=0.0,
                    keywords=[],
                    extracted_drugs=[],
                    extracted_symptoms=[],
                    extracted_demographics=[]
                ),
                medical_analysis=None,
                risk_assessment=None,
                smart_response=error_response,
                processing_metadata={
                    "processing_time": 0.0,
                    "components_used": [],
                    "error": str(e)
                }
            )
    
    def _should_perform_vector_search(self, classification: QueryClassification) -> bool:
        """Determine if vector search should be performed based on query content"""
        
        # Always search if drugs are mentioned
        if classification.extracted_drugs:
            logger.info(f"Vector search triggered by drugs: {classification.extracted_drugs}")
            return True
        
        # Always search if demographics are mentioned
        if classification.extracted_demographics:
            logger.info(f"Vector search triggered by demographics: {classification.extracted_demographics}")
            return True
        
        # Search if specific symptoms are mentioned
        if classification.extracted_symptoms:
            logger.info(f"Vector search triggered by symptoms: {classification.extracted_symptoms}")
            return True
        
        # Check query type - skip for general info queries
        if classification.query_type == QueryType.GENERAL_INFO:
            logger.info("Vector search skipped for general information query")
            return False
        
        # For specific medical queries without drugs/demographics, check for medical keywords
        medical_keywords = [
            'interaction', 'contraindication', 'side effect', 'adverse',
            'medication', 'drug', 'prescription', 'dose', 'dosage',
            'risk', 'dangerous', 'warning', 'caution', 'safety'
        ]
        
        query_lower = ' '.join(classification.keywords).lower()
        for keyword in medical_keywords:
            if keyword in query_lower:
                logger.info(f"Vector search triggered by medical keyword: {keyword}")
                return True
        
        # Default: perform search for specific medical queries
        if classification.query_type == QueryType.SPECIFIC_MEDICAL:
            logger.info("Vector search performed for specific medical query")
            return True
        
        logger.info("Vector search skipped as default")
        return False