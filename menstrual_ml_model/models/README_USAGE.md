# Trained Model Usage Guide

This directory contains the trained menstrual disturbance prediction model and its components.

## Model Files

- `menstrual_prediction_model.pkl` - Trained Random Forest model
- `menstrual_prediction_model_features.pkl` - Feature names and order
- `menstrual_prediction_model_metadata.json` - Model metadata and performance metrics
- `menstrual_prediction_model_evaluation.json` - Detailed evaluation results

## Model Performance

**Training Results:**
- F1 Score: 0.744
- ROC AUC: 0.923 (excellent)
- Sensitivity: 78.8% (correctly identifies 78.8% of menstrual issues)
- Specificity: 90.1% (correctly identifies 90.1% of cases without issues)
- Precision: 70.5% (70.5% of high-risk predictions are accurate)

**Top Risk Factors:**
1. Age (importance: 0.236)
2. NonMenstrual_Dominant drugs (importance: 0.236)
3. Menstrual_Dominant drugs (importance: 0.106)
4. NonMenstrual_Strong drugs (importance: 0.105)
5. NonMenstrual_Exclusive drugs (importance: 0.099)

## Quick Usage

```python
import sys
sys.path.append('../')

from predictor import MenstrualRiskPredictor

# Load the trained model
predictor = MenstrualRiskPredictor(
    model_path="menstrual_prediction_model.pkl",
    features_path="menstrual_prediction_model_features.pkl", 
    categories_path="../menstrual_correlation_categories.json"
)

# Make prediction
result = predictor.predict_menstrual_risk(
    patient_drugs=['MIRENA', 'SERTRALINE'],
    patient_age=28,
    patient_weight=65,
    patient_sex='F'
)

print(f"Risk Level: {result['risk_level']}")
print(f"Probability: {result['risk_probability']:.1%}")
```

## Input Features Expected

The model expects 15 features:
1. **age** - Patient age (numeric)
2. **wt** - Patient weight in kg (numeric) 
3. **sex_F** - Female gender (0/1)
4. **sex_M** - Male gender (0/1)
5. **sex_UNK** - Unknown gender (0/1)
6. **NonMenstrual_Exclusive** - Count of drugs never associated with menstrual events
7. **NonMenstrual_Dominant** - Count of drugs with 1-10% menstrual correlation
8. **NonMenstrual_Strong** - Count of drugs with 11-20% menstrual correlation
9. **NonMenstrual_Moderate** - Count of drugs with 21-30% menstrual correlation
10. **NonMenstrual_Slight** - Count of drugs with 31-40% menstrual correlation
11. **Neutral_Low** - Count of drugs with 41-50% menstrual correlation
12. **Neutral_High** - Count of drugs with 51-60% menstrual correlation
13. **Menstrual_Slight** - Count of drugs with 61-70% menstrual correlation
14. **Menstrual_Strong** - Count of drugs with 71-80% menstrual correlation
15. **Menstrual_Dominant** - Count of drugs with 81-100% menstrual correlation

## Drug Categorization

The model uses correlation-based drug categories from `menstrual_correlation_categories.json` with 57,266 drugs classified into 10 categories based on their frequency of occurrence with menstrual events.

## Training Data

- **Total samples**: 135,312 patients
- **Training samples**: 108,249 (80%)
- **Test samples**: 27,063 (20%)
- **Menstrual events**: 31,226 (23.1%)
- **Non-menstrual events**: 104,086 (76.9%)

## Clinical Interpretation

- **Use for decision support**, not replacement of clinical judgment
- **Focus monitoring** on patients identified as HIGH or MODERATE risk
- **Consider menstrual history** when prescribing medications in high-importance categories
- **Update model regularly** with new data to maintain performance