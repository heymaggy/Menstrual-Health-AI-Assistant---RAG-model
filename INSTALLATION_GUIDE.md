# Menstrual Health RAG System - Installation Guide

## Overview
This guide provides step-by-step instructions for installing and setting up the Menstrual Health RAG (Retrieval-Augmented Generation) system on your local machine.

## Table of Contents
1. [System Requirements](#system-requirements)
2. [Environment Setup](#environment-setup)
3. [Dependencies Installation](#dependencies-installation)
4. [Data Setup](#data-setup)
5. [Model Configuration](#model-configuration)
6. [Running the System](#running-the-system)
7. [Verification & Testing](#verification--testing)
8. [Troubleshooting](#troubleshooting)
9. [Advanced Configuration](#advanced-configuration)

---

## System Requirements

### **Minimum Requirements**
- **OS**: Windows 10/11, macOS 10.15+, or Linux (Ubuntu 18.04+)
- **RAM**: 8 GB (16 GB recommended)
- **Storage**: 10 GB free space
- **Python**: 3.8 or higher
- **GPU**: Optional (CUDA-compatible for faster inference)

### **Recommended Requirements**
- **RAM**: 16 GB or more
- **Storage**: 20 GB+ free space (for embeddings cache)
- **GPU**: NVIDIA GPU with 6 GB+ VRAM
- **CPU**: Multi-core processor (Intel i5/AMD Ryzen 5 or better)

---

## Environment Setup

### **1. Clone the Repository**
```bash
git clone <repository-url>
cd Knowledge_base
```

### **2. Create Python Virtual Environment**

#### **Using venv (Recommended)**
```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
"C:/Users/nandh/OneDrive/Desktop/DELICIA/RAG CODE/Knowledge_base/rag_env/Scripts/Activate.ps1"
# Create virtual environment
python -m venv rag_env

# Activate virtual environment
# On Windows:
rag_env\Scripts\activate

# On macOS/Linux:
source rag_env/bin/activate
```

#### **Using conda (Alternative)**
```bash
# Create conda environment
conda create -n rag_env python=3.9
conda activate rag_env
```

### **3. Verify Python Installation**
```bash
python --version  # Should show Python 3.8+
pip --version     # Verify pip is available
```

---

## Dependencies Installation

### **1. Install Core Dependencies**
```bash
# Install main requirements
pip install -r requirements.txt
```

### **2. Core Requirements List**
The system requires these key packages:
```
# Core ML and NLP
scikit-learn>=1.3.0
sentence-transformers>=2.2.2
transformers>=4.21.0

# Vector Database
faiss-cpu>=1.7.4

# Web Interface
streamlit>=1.25.0

# Data Processing
pandas>=2.0.0
numpy>=1.24.0

# Utilities
requests>=2.31.0
```

### **3. GPU Support (Optional)**
For faster inference with CUDA:
```bash
# Uninstall CPU version
pip uninstall faiss-cpu

# Install GPU version
pip install faiss-gpu

# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### **4. Verify Installation**
```bash
python -c "import sklearn, sentence_transformers, streamlit, faiss, pandas; print('All dependencies installed successfully!')"
```

---

## Data Setup

### **1. Download Required Data Files**
The system requires several data files. Create the data directory structure:

```bash
mkdir -p data/FAERS
mkdir -p data/embeddings
mkdir -p menstrual_ml_model/outputs/models/menstrual_prediction_model
```

### **2. FAERS Database Setup**
```bash
# Download FAERS data (placeholder - replace with actual source)
# The system expects processed FAERS data in data/FAERS/
# Contact the repository maintainer for access to preprocessed data

# Expected files:
# - data/FAERS/faers_index.bin
# - data/FAERS/faers_documents.json
```

### **3. ML Model Files**
```bash
# Place the trained menstrual prediction model files:
# - menstrual_ml_model/outputs/models/menstrual_prediction_model/menstrual_prediction_model.pkl
# - menstrual_ml_model/outputs/models/menstrual_prediction_model/menstrual_correlation_categories.json
```

### **4. Vector Database Initialization**
```bash
# The FAISS vector database will be automatically loaded from:
# data/FAISS/faiss_index.bin
# data/FAISS/documents.json

# If files are missing, the system will attempt to rebuild from FAERS data
```

---

## Model Configuration

### **1. BioBERT Model Download**
The system automatically downloads the BioBERT model on first run:
```python
# Model: dmis-lab/biobert-v1.1
# Size: ~440 MB
# Location: ~/.cache/huggingface/transformers/
```

### **2. Configure Model Paths**
Edit `menstrual_ai/core/menstrual_risk_predictor.py` if needed:
```python
# Update paths if models are in different locations
MODEL_PATH = "menstrual_ml_model/outputs/models/menstrual_prediction_model/menstrual_prediction_model.pkl"
CATEGORIES_PATH = "menstrual_ml_model/outputs/models/menstrual_prediction_model/menstrual_correlation_categories.json"
```

### **3. Environment Variables (Optional)**
Create a `.env` file for configuration:
```env
# Optional environment variables
FAERS_DATA_PATH=data/FAERS
MODEL_CACHE_DIR=~/.cache/menstrual_rag
LOG_LEVEL=INFO
```

---

## Running the System

### **1. Launch the Web Interface**
```bash
# Activate virtual environment
rag_env\Scripts\activate  # Windows
# source rag_env/bin/activate  # macOS/Linux

# Run the Streamlit application
streamlit run menstrual_ai/web/clean_web_ui.py
```

### **2. Alternative Launch Methods**

#### **Using the Launch Script**
```bash
python launch_clean_web.py
```

#### **Command Line Interface**
```bash
# For direct API access
python -c "
from menstrual_ai.core.intelligent_unified_system import IntelligentUnifiedSystem
system = IntelligentUnifiedSystem()
system.initialize()
result = system.process_query('What are the symptoms of PCOS?')
print(result)
"
```

### **3. Access the Application**
- Open your web browser
- Navigate to: `http://localhost:8501`
- The application should load with the RAG interface

---

## Verification & Testing

### **1. System Health Check**
```bash
# Run basic system test
python -c "
from menstrual_ai.core.intelligent_unified_system import IntelligentUnifiedSystem
system = IntelligentUnifiedSystem()
print('Initializing system...')
if system.initialize():
    print('✅ System initialized successfully!')
    print(f'Vector database: {system.rag_system.vector_store.total_embeddings} embeddings loaded')
    print(f'ML model loaded: {system.ml_predictor.model is not None}')
else:
    print('❌ System initialization failed')
"
```

### **2. Test Queries**
Try these test queries in the web interface:

#### **General Knowledge Test**
```
Query: "What are the symptoms of PCOS?"
Expected: Educational response without risk assessment
```

#### **Specific Medical Test**
```
Query: "I'm 25 taking birth control. Will this affect my periods?"
Expected: Risk assessment with FAERS evidence
```

#### **Multi-Drug Test**
```
Query: "I take metformin and ibuprofen. How risky is this?"
Expected: Combined drug analysis with evidence
```

### **3. Performance Verification**
```bash
# Check response times and accuracy
python test_rag_components.py
```

---

## Troubleshooting

### **Common Issues & Solutions**

#### **1. Import Errors**
```
Error: ModuleNotFoundError: No module named 'sentence_transformers'
Solution: Ensure virtual environment is activated and dependencies installed
```

#### **2. FAISS Installation Issues**
```
Error: Cannot import faiss
Solution: 
- On Windows: pip install faiss-cpu
- On Linux: conda install faiss-cpu -c conda-forge
- For GPU: pip install faiss-gpu
```

#### **3. Model Download Failures**
```
Error: HTTPSConnectionPool error when downloading BioBERT
Solution: 
- Check internet connection
- Set proxy if needed: export https_proxy=http://proxy:port
- Manual download: huggingface-cli download dmis-lab/biobert-v1.1
```

#### **4. Memory Issues**
```
Error: CUDA out of memory / System memory insufficient
Solution:
- Reduce batch size in config
- Use CPU-only mode: set CUDA_VISIBLE_DEVICES=""
- Increase system RAM or swap
```

#### **5. FAERS Data Missing**
```
Error: FAERS vector database not found
Solution:
- Ensure data/FAERS/ contains required files
- Contact maintainer for preprocessed data access
- Check file permissions
```

#### **6. Streamlit Port Issues**
```
Error: Port 8501 already in use
Solution:
streamlit run menstrual_ai/web/clean_web_ui.py --server.port 8502
```

### **Debug Mode**
Enable verbose logging for troubleshooting:
```bash
export LOG_LEVEL=DEBUG
python launch_clean_web.py
```

---

## Advanced Configuration

### **1. Performance Optimization**

#### **GPU Acceleration**
```python
# Configure GPU usage in config
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32 if DEVICE == "cuda" else 8
```

#### **Memory Optimization**
```python
# Reduce model precision for lower memory usage
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
```

### **2. Custom Model Integration**
```python
# Replace default BioBERT with custom model
from sentence_transformers import SentenceTransformer

custom_model = SentenceTransformer('path/to/your/model')
# Update in intelligent_rag_system.py
```

### **3. Database Configuration**
```python
# Custom FAISS index settings
import faiss

# Use different FAISS index type
index = faiss.IndexFlatIP(768)  # Inner product instead of L2
```

### **4. Web Interface Customization**
```python
# Modify menstrual_ai/web/clean_web_ui.py
st.set_page_config(
    page_title="Custom RAG System",
    page_icon="🔬",
    layout="wide"
)
```

### **5. API Deployment**
For production deployment, consider:
```python
# FastAPI wrapper (create api_server.py)
from fastapi import FastAPI
from menstrual_ai.core.intelligent_unified_system import IntelligentUnifiedSystem

app = FastAPI()
rag_system = IntelligentUnifiedSystem()

@app.post("/query")
async def process_query(query: str):
    return rag_system.process_query(query)
```

### **6. Docker Deployment**
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "menstrual_ai/web/clean_web_ui.py", "--server.address", "0.0.0.0"]
```

---

## Evaluation System Setup

### **1. Install Evaluation Dependencies**
```bash
# Additional packages for evaluation
pip install matplotlib seaborn plotly kaleido
```

### **2. Run Evaluation Pipeline**
```bash
# Run comprehensive evaluation
python evaluation/evaluation_pipeline.py

# View results
ls evaluation/results_archive/
```

### **3. Generate Custom Evaluations**
```python
from evaluation.rag_evaluator import RAGEvaluator

evaluator = RAGEvaluator()
evaluator.initialize_system()
result = evaluator.evaluate_query("Your test query")
```

---

## Maintenance & Updates

### **1. Regular Updates**
```bash
# Update dependencies
pip install --upgrade -r requirements.txt

# Update models (if needed)
rm -rf ~/.cache/huggingface/transformers/
# Models will re-download on next run
```

### **2. Data Refresh**
```bash
# Update FAERS database (when new data available)
# Replace files in data/FAERS/
# Restart system to reload
```

### **3. Model Retraining**
```bash
# Retrain ML models (if new data available)
cd menstrual_ml_model/
python train_model.py
```

---

## Support & Resources

### **Documentation**
- `PIPELINE_WORKFLOW.md` - System architecture
- `EVALUATION_METHODOLOGY.md` - Evaluation details
- `evaluation/results_archive/` - Performance benchmarks

### **Getting Help**
1. Check troubleshooting section above
2. Review system logs for error details
3. Verify all dependencies are correctly installed
4. Test with simple queries first

### **Contributing**
1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Submit pull request with documentation

---

## Quick Start Summary

For experienced users, here's the quick setup:

```bash
# 1. Setup environment
python -m venv rag_env
rag_env\Scripts\activate  # Windows
pip install -r requirements.txt

# 2. Verify installation
python -c "import streamlit, faiss, sentence_transformers; print('Ready!')"

# 3. Launch system
streamlit run menstrual_ai/web/clean_web_ui.py

# 4. Test with sample query
# Navigate to http://localhost:8501
# Try: "What are the symptoms of PCOS?"
```

Your RAG system should now be fully operational! 🎉