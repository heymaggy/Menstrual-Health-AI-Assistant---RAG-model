#!/usr/bin/env python3
"""
Intelligent Unified System
==========================

Complete integration of:
1. Gemma3-based drug extraction and analysis
2. Improved ML risk assessment 
3. Vector search with BioBERT
4. Conversational AI responses
"""

from .menstrual_risk_predictor import MenstrualRiskPredictor
from .intelligent_rag_system import IntelligentRAGSystem
import requests
import numpy as np
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

class IntelligentUnifiedSystem:
    """Complete intelligent system combining all components"""
    
    def __init__(self):
        self.ml_predictor = MenstrualRiskPredictor()
        self.rag_system = IntelligentRAGSystem()
        self.initialized = False
    
    def initialize(self) -> bool:
        """Initialize all components"""
        try:
            # Initialize RAG system (vector database, etc.)
            if not self.rag_system.initialize_system():
                logger.error("Failed to initialize RAG system")
                return False
            
            self.initialized = True
            logger.info("✅ Intelligent Unified System ready!")
            return True
            
        except Exception as e:
            logger.error(f"System initialization failed: {e}")
            return False
    
    def process_query(self, query: str) -> Dict[str, Any]:
        """Process query through complete intelligent pipeline"""
        
        if not self.initialized:
            return {"error": "System not initialized"}
        
        start_time = datetime.now()
        
        try:
            # Step 1: ML analysis with reliable drug extraction (do this first)
            logger.info("Step 1: ML drug analysis and risk prediction")
            ml_result = self.ml_predictor.analyze_query(query)
            
            # Step 2: Smart query classification using ML results
            logger.info("Step 2: Smart query classification using ML analysis")
            query_type = self._classify_query_smart(query, ml_result)
            
            # Step 3: Conditional vector search based on smart classification
            cases = []
            if query_type['needs_evidence']:
                logger.info("Step 3: Enhanced BioBERT vector search (evidence needed)")
                cases = self._enhanced_case_retrieval(query, ml_result)
            else:
                logger.info("Step 3: Skipping vector search (general knowledge question)")
            
            # Step 4: Generate intelligent conversational response with integrated evidence
            logger.info("Step 4: Generating intelligent response with integrated evidence")
            conversational_response = self._generate_intelligent_response_with_evidence(
                query, ml_result, cases, query_type
            )
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return {
                'success': True,
                'ml_analysis': ml_result,
                'vector_cases': cases,
                'conversational_response': conversational_response,
                'query_type': query_type,
                'processing_time': processing_time,
                'timestamp': start_time.isoformat()
            }
            
        except Exception as e:
            logger.error(f"Query processing failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'fallback_response': self._generate_fallback_response(query)
            }
    
    def _classify_query_smart(self, query: str, ml_result: Dict) -> Dict[str, Any]:
        """Simple and obvious classification: if ML found drugs/demographics, it's specific medical"""
        
        # Use ML analysis results - no heuristics needed
        drugs_found = ml_result.get('drugs_found', False)
        extracted_drugs = ml_result.get('extracted_drugs', [])
        demographics = ml_result.get('extracted_demographics', {})
        
        # Simple logic: if ML extracted medical context, it's specific medical
        if drugs_found or demographics:
            needs_evidence = True
            query_category = 'specific_medical'
            reasoning = f"ML extracted: {len(extracted_drugs)} drugs, {len(demographics)} demographics"
        else:
            # No drugs or demographics found = general knowledge
            needs_evidence = False
            query_category = 'general_knowledge'
            reasoning = "No drugs or demographics detected by ML"
        
        classification = {
            'needs_evidence': needs_evidence,
            'reasoning': reasoning,
            'query_category': query_category,
            'has_drugs': drugs_found,
            'has_demographics': bool(demographics)
        }
        
        logger.info(f"Classification: {query_category} (evidence: {needs_evidence}) - {reasoning}")
        return classification
    
    def _generate_intelligent_response_with_evidence(self, query: str, ml_result: Dict, cases: List[Dict], query_type: Dict) -> str:
        """Generate intelligent conversational response with integrated evidence"""
        
        # Build context based on query type and available data
        context_parts = []
        evidence_summary = ""
        
        # For specific medical queries, include ML analysis
        if query_type['query_category'] == 'specific_medical' and ml_result.get('drugs_found'):
            drugs = ml_result.get('extracted_drugs', [])
            risk_level = ml_result.get('risk_level', 'UNKNOWN')
            risk_prob = ml_result.get('risk_probability', 0)
            
            ml_context = f"""
ML Risk Assessment:
- Medications: {', '.join(drugs)}
- Risk level: {risk_level} ({risk_prob:.1%} probability)
- Recommendations: {'; '.join(ml_result.get('recommendations', [])[:2])}
"""
            context_parts.append(ml_context)
        
        # Include medical evidence if available
        if cases:
            evidence_texts = []
            for case in cases[:3]:  # Top 3 most relevant
                case_text = self._clean_case_text_for_display(case['document'][:200])
                evidence_texts.append(case_text)
            
            evidence_summary = f"""
Medical Evidence Summary:
Found {len(cases)} relevant medical cases. Key evidence includes:
{'; '.join(evidence_texts[:2])}
"""
            context_parts.append(evidence_summary)
        
        # Create tailored prompt based on query type
        if query_type['query_category'] == 'general_knowledge':
            prompt = f"""Provide a clear, educational answer about this menstrual health topic.

Question: {query}

Give a concise explanation using simple language. End with: "Please consult a healthcare provider for personalized medical advice."

Response:"""
        else:
            # Specific medical query - present data factually
            drugs = ml_result.get('extracted_drugs', [])
            risk_level = ml_result.get('risk_level', 'N/A')
            risk_prob = ml_result.get('risk_probability', 0)
            
            # Format evidence cases naturally
            evidence_summary = ""
            if cases:
                evidence_summary = f"\n\nFrom the FAERS database, I found {len(cases)} relevant cases. Here are some examples:\n"
                for i, case in enumerate(cases[:3], 1):
                    case_text = case.get('document', '')[:200]
                    evidence_summary += f"• Case {i}: {case_text}...\n"
            
            prompt = f"""Present this medical data summary for the user's query about: {', '.join(drugs) if drugs else 'their medications'}

ML Risk Analysis:
- Medications: {', '.join(drugs)}
- Risk Level: {risk_level} ({risk_prob:.1%} probability)

{evidence_summary}

Write a brief, factual summary that:
1. States what medications were analyzed
2. Reports the risk assessment results
3. Lists the evidence cases naturally
4. Ends with: "This analysis is based on the FAERS database. I'm a RAG model trained on adverse event reports. Please consult your healthcare provider for medical advice."

Keep it concise and factual - no medical suggestions or diagnoses.

Response:"""
        
        try:
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "gemma3:1b",
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "max_tokens": 400
                    }
                },
                timeout=180
            )
            
            if response.status_code == 200:
                llm_response = response.json().get('response', '').strip()
                
                # For specific medical queries with evidence, add a subtle citation note
                if cases and query_type['query_category'] == 'specific_medical':
                    llm_response += f"\n\n*This response is informed by analysis of {len(cases)} relevant medical cases from our database.*"
                
                return llm_response
            else:
                logger.warning(f"LLM API call failed: {response.status_code}")
                return self._generate_fallback_response(query, ml_result, cases)
                
        except Exception as e:
            logger.warning(f"LLM response generation failed: {e}")
            return self._generate_fallback_response(query, ml_result, cases)
    
    def _generate_fallback_response(self, query: str, ml_result: Dict = None, cases: List = None) -> str:
        """Generate fallback response when LLM is unavailable"""
        
        response = "I can help with your menstrual health question! "
        
        if ml_result and ml_result.get('drugs_found'):
            drugs = ml_result.get('extracted_drugs', [])
            risk_level = ml_result.get('risk_level', 'UNKNOWN')
            risk_prob = ml_result.get('risk_probability', 0)
            
            response += f"\n\n**Medication Analysis:** I detected that you're taking {', '.join(drugs)}. "
            response += f"Based on our analysis, these medications have a {risk_level} risk ({risk_prob:.1%}) of affecting your menstrual cycle. "
            
            recommendations = ml_result.get('recommendations', [])
            if recommendations:
                response += f"\n\n**Recommendations:**\n"
                for rec in recommendations[:3]:
                    response += f"• {rec}\n"
        
        if cases:
            response += f"\n\n**Medical Database:** I found {len(cases)} relevant cases in our medical database that might help inform your situation. "
        
        response += "\n\nFor personalized medical advice, please consult with your healthcare provider. This information is for educational purposes only."
        
        return response
    
    def _clean_case_text_for_display(self, case_text: str) -> str:
        """Clean case text to remove database-specific drug names and IDs"""
        import re
        
        # Remove common database patterns
        cleaned_text = case_text
        
        # Remove drug names that are too technical/database-specific
        patterns_to_remove = [
            r'\b[A-Z0-9]{8,}\b',  # Remove long alphanumeric codes
            r'\bLOT [A-Z0-9]+\b',  # Remove lot numbers
            r'\b[A-Z]{2,3}[0-9]+[A-Z]*\b',  # Remove product codes
            r'\bCASE[#\s]*[0-9]+\b',  # Remove case numbers
            r'\bID[#\s]*[0-9]+\b',   # Remove ID numbers
        ]
        
        for pattern in patterns_to_remove:
            cleaned_text = re.sub(pattern, '[medication]', cleaned_text, flags=re.IGNORECASE)
        
        # Replace specific database drug names with generic terms
        replacements = {
            r'\b[A-Z\s]+\s+ORAL\s+TABLET\b': 'oral medication',
            r'\b[A-Z\s]+\s+INJECTION\b': 'injectable medication',
            r'\b[A-Z\s]+\s+CAPSULE\b': 'oral medication',
            r'\bUNKNOWN\s+DRUG\b': 'medication',
            r'\bDRUG\s+NAME\s+NOT\s+PROVIDED\b': 'medication'
        }
        
        for pattern, replacement in replacements.items():
            cleaned_text = re.sub(pattern, replacement, cleaned_text, flags=re.IGNORECASE)
        
        return cleaned_text
    
    def _enhanced_case_retrieval(self, query: str, ml_result: Dict) -> List[Dict]:
        """Enhanced case retrieval with improved drug-specific matching"""
        
        all_cases = []
        
        # 1. Drug-specific searches with higher priority (if drugs detected)
        if ml_result.get('drugs_found'):
            drugs = ml_result.get('extracted_drugs', [])
            
            for drug in drugs[:2]:  # Focus on top 2 drugs only
                # Clean drug name for search
                clean_drug = drug.replace(' IUD', '').replace(' PILL', '').strip()
                
                # Multiple targeted searches for better results
                drug_queries = [
                    f"{clean_drug} menstrual irregularities",
                    f"{clean_drug} period changes side effects",
                    f"{clean_drug} menstrual bleeding",
                    f"medication {clean_drug} menstrual cycle"
                ]
                
                for drug_query in drug_queries:
                    drug_cases = self.rag_system.perform_vector_search(drug_query, n_results=5)
                    
                    # Enhanced filtering for drug-specific relevance
                    for case in drug_cases:
                        # Check if case actually mentions the drug or related terms
                        case_text = case['document'].upper()
                        drug_mentioned = (
                            clean_drug.upper() in case_text or
                            'MENSTRUAL' in case_text or
                            'PERIOD' in case_text or
                            'CYCLE' in case_text
                        )
                        
                        if drug_mentioned:
                            case['evidence_type'] = f'drug_specific_{clean_drug.lower()}'
                            case['supporting_drug'] = clean_drug
                            case['relevance_score'] = case.get('similarity', 0) + 0.2  # Boost drug-specific
                            all_cases.append(case)
        
        # 2. General menstrual query search (with lower priority)
        general_query = query.replace('paracetamol', 'pain medication').replace('acetaminophen', 'pain medication')
        general_cases = self.rag_system.perform_vector_search(general_query, n_results=8)
        
        for case in general_cases:
            case['evidence_type'] = 'general_menstrual'
            case['relevance_score'] = case.get('similarity', 0)
            all_cases.append(case)
        
        # 3. Risk-level specific searches
        risk_level = ml_result.get('risk_level', 'UNKNOWN')
        if risk_level in ['HIGH', 'MODERATE']:
            # Search for similar risk scenarios
            risk_query = f"menstrual disturbance {risk_level.lower()} risk medication side effects"
            risk_cases = self.rag_system.perform_vector_search(risk_query, n_results=8)
            
            for case in risk_cases:
                case['evidence_type'] = f'risk_level_{risk_level.lower()}'
                case['supports_claim'] = f'Support for {risk_level} risk assessment'
            
            all_cases.extend(risk_cases)
        
        # 4. Demographics-based search (if age/gender info available)
        extracted_features = ml_result.get('extracted_features', {})
        demographics = extracted_features.get('demographics', {}) if extracted_features else {}
        
        if demographics.get('age'):
            age = demographics['age']
            age_query = f"age {age} menstrual cycle medication effects"
            age_cases = self.rag_system.perform_vector_search(age_query, n_results=5)
            
            for case in age_cases:
                case['evidence_type'] = 'demographic_age'
                case['supports_claim'] = f'Age-related evidence (age {age})'
            
            all_cases.extend(age_cases)
        
        # 3. Remove duplicates and rank by relevance
        seen_docs = set()
        unique_cases = []
        
        for case in all_cases:
            doc_key = case['document'][:100]  # Use first 100 chars as key
            if doc_key not in seen_docs:
                seen_docs.add(doc_key)
                unique_cases.append(case)
        
        # Sort by relevance score (drug-specific cases get priority)
        unique_cases.sort(key=lambda x: x.get('relevance_score', x.get('similarity', 0)), reverse=True)
        
        # Return top 10 most relevant cases (reduced for better quality)
        return unique_cases[:10]
    
    def _categorize_supporting_cases(self, cases: List[Dict], ml_result: Dict) -> Dict[str, List[Dict]]:
        """Categorize cases by how they support the ML assessment"""
        
        categorized = {
            'drug_evidence': [],
            'risk_evidence': [],
            'demographic_evidence': [],
            'general_evidence': []
        }
        
        drugs = ml_result.get('extracted_drugs', [])
        risk_level = ml_result.get('risk_level', 'UNKNOWN')
        
        for case in cases:
            doc_lower = case['document'].lower()
            
            # Check for drug-specific evidence
            drug_mentioned = False
            for drug in drugs:
                if drug.lower() in doc_lower:
                    case['supporting_drug'] = drug
                    categorized['drug_evidence'].append(case)
                    drug_mentioned = True
                    break
            
            if drug_mentioned:
                continue
                
            # Check for risk-level evidence
            if risk_level in ['HIGH', 'MODERATE']:
                risk_keywords = ['severe', 'serious', 'significant', 'major'] if risk_level == 'HIGH' else ['moderate', 'mild', 'some']
                if any(keyword in doc_lower for keyword in risk_keywords):
                    case['supporting_risk'] = risk_level
                    categorized['risk_evidence'].append(case)
                    continue
            
            # Check for demographic evidence
            if any(word in doc_lower for word in ['age', 'young', 'adult', 'elderly']):
                categorized['demographic_evidence'].append(case)
                continue
            
            # General evidence
            categorized['general_evidence'].append(case)
        
        return categorized

def main():
    """Test the complete intelligent unified system"""
    
    print("Testing Complete Intelligent Unified System")
    print("=" * 60)
    
    # Initialize system
    system = IntelligentUnifiedSystem()
    
    print("Initializing system...")
    if not system.initialize():
        print("❌ System initialization failed")
        return
    
    print("✅ System ready!\n")
    
    # Test queries
    test_queries = [
        "I am taking alprazolam, will this affect my period?",
        "I just started Nexplanon birth control, what should I expect?",
        "I'm on Mirena IUD and having irregular bleeding - is this normal?"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"Test {i}: {query}")
        print("-" * 50)
        
        result = system.process_query(query)
        
        if result.get('success'):
            print(f"Processing time: {result['processing_time']:.2f} seconds")
            print(f"Drugs detected: {result['ml_analysis'].get('extracted_drugs', [])}")
            print(f"Risk level: {result['ml_analysis'].get('risk_level', 'N/A')}")
            print(f"Cases found: {len(result['vector_cases'])}")
            print(f"\nResponse: {result['conversational_response'][:200]}...")
        else:
            print(f"Error: {result.get('error', 'Unknown error')}")
        
        print("\n" + "=" * 60 + "\n")

if __name__ == "__main__":
    main()