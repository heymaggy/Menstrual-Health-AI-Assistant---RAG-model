#!/usr/bin/env python3
"""
Clean Menstrual Health Chat Web UI
==================================

Simple, production-ready Streamlit interface for menstrual health queries.
Uses only pre-built components:
- Pre-trained ML risk assessment models
- Pre-built BioBERT vector database  
- Casual conversational chat bot
"""

import streamlit as st
import pandas as pd
import os
import sys
import logging
from typing import Dict, List, Any, Optional

# Add project root to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from menstrual_ai.core.intelligent_unified_system import IntelligentUnifiedSystem
import requests
import numpy as np
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def build_conversation_context(current_question: str) -> str:
    """Build conversation context for the LLM"""
    if not st.session_state.conversation_context:
        return current_question
    
    # Include last 3 exchanges for context
    context_parts = []
    recent_context = st.session_state.conversation_context[-3:]
    
    for exchange in recent_context:
        context_parts.append(f"User: {exchange['user']}")
        context_parts.append(f"Assistant: {exchange['assistant'][:200]}...")
    
    context_parts.append(f"User: {current_question}")
    
    return "\n".join(context_parts)

def generate_unified_response(context_prompt: str, cases: List[Dict], ml_result: Optional[Dict]) -> str:
    """Generate unified response combining casual tone with technical evidence"""
    try:
        # Prepare context from cases
        case_context = ""
        if cases:
            case_context = "\n\nRelevant medical cases:\n"
            for i, case in enumerate(cases[:5], 1):
                case_context += f"{i}. {case['document'][:200]}...\n"
        
        # Include ML assessment in context
        ml_context = ""
        if ml_result and ml_result.get('drugs_found'):
            drugs = ml_result.get('extracted_drugs', [])
            risk_level = ml_result.get('risk_level', 'UNKNOWN')
            risk_prob = ml_result.get('risk_probability', 0)
            ml_context = f"\n\nML Risk Assessment: {', '.join(drugs)} - {risk_level} risk ({risk_prob:.1%})"
        
        # Create unified prompt
        prompt = f"""You are a supportive menstrual health assistant. Provide a conversational, empathetic response that incorporates medical evidence.

Conversation context:
{context_prompt}

Medical evidence available:{case_context}{ml_context}

Please provide a helpful response that:
- Uses a warm, conversational tone
- References relevant medical evidence when available  
- Acknowledges the conversation context
- Explains things simply but accurately
- Shows empathy and understanding
- Includes practical advice
- Encourages consulting healthcare providers when appropriate

Response:"""

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "gemma3:1b",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "max_tokens": 300
                }
            },
            timeout=300
        )
        
        if response.status_code == 200:
            return response.json().get('response', '').strip()
        else:
            logger.warning(f"LLM API call failed: {response.status_code}")
            return "I'm having trouble generating a response right now, but I can see your question and I'm here to help with menstrual health topics."
            
    except Exception as e:
        logger.warning(f"Unified response generation failed: {e}")
        
        # Generate a fallback response using the available data
        fallback = "I can help with your menstrual health question! "
        
        if ml_result and ml_result.get('drugs_found'):
            drugs = ml_result.get('extracted_drugs', [])
            risk_level = ml_result.get('risk_level', 'UNKNOWN')
            risk_prob = ml_result.get('risk_probability', 0)
            
            fallback += f"I noticed you mentioned {', '.join(drugs)}. "
            fallback += f"Based on our ML analysis, these medications have a {risk_level} risk ({risk_prob:.1%}) of affecting menstrual cycles. "
        
        if cases:
            fallback += f"I found {len(cases)} relevant cases in our medical database that might help answer your question. "
        
        fallback += "For personalized medical advice, please consult with your healthcare provider."
        
        return fallback

def display_unified_response(llm_response: str, ml_result: Optional[Dict], cases: List[Dict]):
    """Display the unified response with all components"""
    
    # Main LLM response
    st.markdown("### 🤖 AI Assistant")
    st.markdown('<div class="response-box">', unsafe_allow_html=True)
    st.markdown(llm_response)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # ML Risk Assessment (if applicable)
    if ml_result and ml_result.get('drugs_found'):
        show_ml_prediction(ml_result)
    
    # Supporting evidence (collapsible)
    if cases:
        with st.expander(f"📊 Supporting Evidence ({len(cases)} relevant cases found)"):
            st.write("**Similar cases from medical database:**")
            for i, case in enumerate(cases[:3], 1):
                similarity = case.get('similarity', 0)
                st.write(f"**Case {i}** (relevance: {similarity:.1%})")
                # Show full text in expandable format
                with st.container():
                    st.write(f"🔸 **Full Evidence:**")
                    st.text_area(
                        f"Case {i} Evidence",
                        case['document'],
                        height=150,
                        disabled=True,
                        label_visibility="collapsed"
                    )
                if i < len(cases[:3]):
                    st.write("---")

def main():
    """Main Streamlit application"""
    
    # Page configuration
    st.set_page_config(
        page_title="Menstrual Health AI Assistant",
        page_icon="🌸",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        color: #2a5298;
        margin-bottom: 2rem;
    }
    .chat-container {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .response-box {
        background: #ffffff;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    .evidence-box {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 0.75rem;
        margin: 0.5rem 0;
        font-family: 'Segoe UI', sans-serif;
        line-height: 1.5;
    }
    .stTextArea > div > div > textarea {
        background-color: #f8f9fa !important;
        border: 1px solid #dee2e6 !important;
        border-radius: 8px !important;
        font-family: 'Segoe UI', sans-serif !important;
        line-height: 1.5 !important;
        color: #212529 !important;
    }
    /* Fix for disabled text areas - ensure text is visible with stronger specificity */
    .stTextArea textarea[disabled] {
        color: #212529 !important;
        background-color: #f8f9fa !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #212529 !important;
    }
    /* Override Streamlit's light text colors for disabled textareas */
    .st-d8.st-da textarea[disabled],
    .st-d8 textarea[disabled],
    .st-da textarea[disabled] {
        color: #212529 !important;
        -webkit-text-fill-color: #212529 !important;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<h1 class="main-header">🌸 Menstrual Health AI Assistant</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #666;">Get personalized insights about menstrual health and medication effects</p>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'system_initialized' not in st.session_state:
        st.session_state.system_initialized = False
        st.session_state.intelligent_system = None
        st.session_state.chat_history = []
        st.session_state.conversation_context = []  # For maintaining conversation memory
    
    # Initialize components if not done
    if not st.session_state.system_initialized:
        with st.spinner("🚀 Loading AI Assistant..."):
            initialize_system()
    
    # Show interface once system is ready
    if st.session_state.system_initialized:
        show_chat_interface()
    else:
        st.error("❌ System initialization failed. Please refresh the page.")

def initialize_system():
    """Initialize the intelligent unified system silently"""
    try:
        # Initialize intelligent unified system
        st.session_state.intelligent_system = IntelligentUnifiedSystem()
        
        # Initialize all components
        if not st.session_state.intelligent_system.initialize():
            st.error("❌ System initialization failed. Please refresh the page.")
            return
        
        st.session_state.system_initialized = True
        
    except Exception as e:
        logger.error(f"Initialization failed: {e}")
        st.error(f"❌ Initialization failed: {str(e)}. Please refresh the page.")

def show_chat_interface():
    """Show the unified chat interface"""
    
    # Header
    st.markdown("### 💬 Ask Your Question")
    st.markdown("*Get personalized insights with AI-powered analysis and medical evidence*")
    
    # Input section
    col1, col2 = st.columns([4, 1])
    
    with col1:
        user_input = st.text_area(
            "Enter your question or continue the conversation:",
            placeholder="e.g., I'm taking Mirena and Zoloft, will this affect my period?",
            height=100,
            label_visibility="collapsed",
            key="user_input"
        )
    
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)  # Spacing
        ask_button = st.button("Ask Question", type="primary", use_container_width=True)
        
        # Add clear conversation button
        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.conversation_context = []
            st.session_state.chat_history = []
            st.rerun()
    
    # Process query
    if ask_button and user_input.strip():
        process_user_query(user_input.strip())
    
    # Show conversation history
    if st.session_state.conversation_context:
        st.markdown("### 💬 Conversation History")
        
        # Show conversation as a chat
        for i, exchange in enumerate(st.session_state.conversation_context):
            # User message
            st.markdown("**You:**")
            st.markdown(f"💭 {exchange['user']}")
            
            # Assistant response  
            st.markdown("**AI Assistant:**")
            st.markdown(f"🤖 {exchange['assistant'][:300]}{'...' if len(exchange['assistant']) > 300 else ''}")
            
            if i < len(st.session_state.conversation_context) - 1:
                st.markdown("---")

def process_user_query(question: str):
    """Process user query with intelligent unified system"""
    try:
        with st.spinner("🤔 Analyzing your question with AI..."):
            # Process through intelligent unified system
            result = st.session_state.intelligent_system.process_query(question)
            
            if result.get('success'):
                # Extract components
                ml_analysis = result['ml_analysis']
                vector_cases = result['vector_cases'] 
                response = result['conversational_response']
                
                # Store conversation
                st.session_state.conversation_context.append({
                    'user': question,
                    'assistant': response,
                    'timestamp': datetime.now().isoformat()
                })
                
                # Store in history for display
                st.session_state.chat_history.append((question, response, "intelligent"))
                
                # Display intelligent response with query type info
                query_type = result.get('query_type', {})
                display_intelligent_response(response, ml_analysis, vector_cases, result['processing_time'], query_type)
                
            else:
                # Handle errors
                error_msg = result.get('error', 'Unknown error')
                fallback_response = result.get('fallback_response', 'I apologize, but I encountered an issue processing your query.')
                
                st.error(f"❌ Processing error: {error_msg}")
                st.markdown("### 🤖 Fallback Response")
                st.markdown(fallback_response)
    
    except Exception as e:
        st.error(f"❌ Error processing query: {str(e)}")
        logger.error(f"Query processing failed: {e}")

def display_intelligent_response(response: str, ml_analysis: Dict, vector_cases: List, processing_time: float, query_type: Dict = None):
    """Display the intelligent response with integrated evidence"""
    
    # Main AI response with integrated evidence
    if response and response.strip():
        st.markdown("### 🤖 AI Assistant")
        st.markdown('<div class="response-box">', unsafe_allow_html=True)
        st.markdown(response)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Show risk score only for specific medical queries
    if query_type and query_type.get('query_category') == 'specific_medical' and ml_analysis.get('drugs_found'):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            risk_level = ml_analysis.get('risk_level', 'N/A')
            st.metric("Risk Level", risk_level)
        
        with col2:
            risk_prob = ml_analysis.get('risk_probability', 0)
            st.metric("Risk Probability", f"{risk_prob:.1%}")
        
        with col3:
            drugs_found = len(ml_analysis.get('extracted_drugs', []))
            st.metric("Medications Analyzed", drugs_found)
        
        # Show case evidence right under risk assessment
        if vector_cases:
            st.markdown("### 📊 Evidence from FAERS Database")
            st.markdown(f"**{len(vector_cases)} relevant cases found:**")
            
            # Display top 5 cases clearly
            for i, case in enumerate(vector_cases[:5], 1):
                with st.expander(f"Case {i} - {case.get('similarity', 0):.1%} relevance"):
                    case_text = case.get('document', 'No details available')
                    st.markdown(f"**Case Details:**")
                    st.text_area(f"Case {i}", case_text, height=120, disabled=True, label_visibility="collapsed")
                    
                    # Show any extracted metadata if available
                    if case.get('matched_drugs'):
                        st.markdown(f"**Matched Medications:** {', '.join(case['matched_drugs'])}")
                    if case.get('matched_demographics'):
                        st.markdown(f"**Demographics:** {', '.join(case['matched_demographics'])}")
    


if __name__ == "__main__":
    main()
