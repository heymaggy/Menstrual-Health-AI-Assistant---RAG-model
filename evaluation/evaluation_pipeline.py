#!/usr/bin/env python3
"""
Automated Evaluation Pipeline
============================

Complete automated pipeline for running comprehensive RAG evaluations.
"""

import os
import sys
import asyncio
import logging
from typing import List, Dict, Any
import pandas as pd
from datetime import datetime
import json

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from evaluation.rag_evaluator import RAGEvaluator, EvaluationResult
from evaluation.datasets.test_dataset_generator import TestDatasetGenerator, TestQuery
from evaluation.visualizations.visualization_generator import VisualizationGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EvaluationPipeline:
    """Automated pipeline for comprehensive RAG evaluation"""
    
    def __init__(self, output_dir: str = "evaluation/results"):
        """Initialize evaluation pipeline"""
        self.output_dir = output_dir
        self.evaluator = RAGEvaluator(output_dir)
        self.dataset_generator = TestDatasetGenerator()
        self.visualization_generator = VisualizationGenerator()
        
        # Create output directories
        os.makedirs(f"{output_dir}/reports", exist_ok=True)
        os.makedirs(f"{output_dir}/datasets", exist_ok=True)
        
        logger.info("Evaluation Pipeline initialized")
    
    async def run_complete_evaluation(self, num_test_queries: int = 200, 
                                    use_existing_dataset: str = None) -> Dict[str, Any]:
        """Run complete evaluation pipeline"""
        try:
            logger.info("Starting Complete RAG Evaluation Pipeline")
            
            # Step 1: Initialize system
            if not self.evaluator.initialize_system():
                raise Exception("Failed to initialize evaluation system")
            
            # Step 2: Generate or load test dataset
            if use_existing_dataset:
                test_queries = self.dataset_generator.load_dataset(use_existing_dataset)
            else:
                logger.info(f"Generating {num_test_queries} test queries...")
                test_queries = self.dataset_generator.generate_test_dataset(num_test_queries)
                dataset_path = self.dataset_generator.save_dataset(
                    test_queries, 
                    f"evaluation_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                )
                logger.info(f"Test dataset saved: {dataset_path}")
            
            # Step 3: Run evaluations
            logger.info(f"Running evaluation on {len(test_queries)} queries...")
            evaluation_results = await self._run_batch_evaluation(test_queries)
            
            # Step 4: Aggregate results
            logger.info("Aggregating evaluation results...")
            aggregated_results = self.evaluator.get_aggregated_metrics()
            
            # Step 5: Generate comprehensive report
            logger.info("Generating comprehensive report...")
            report = await self._generate_comprehensive_report(
                evaluation_results, aggregated_results, test_queries
            )
            
            # Step 6: Create visualizations
            logger.info("Creating visualizations...")
            visualization_paths = await self._generate_visualizations(
                evaluation_results, aggregated_results
            )
            
            # Step 7: Save final results
            final_report_path = self._save_final_report(report, visualization_paths)
            
            logger.info("Complete evaluation pipeline finished!")
            logger.info(f"Final report: {final_report_path}")
            
            return {
                'success': True,
                'report_path': final_report_path,
                'visualization_paths': visualization_paths,
                'total_queries_evaluated': len(evaluation_results),
                'aggregated_metrics': aggregated_results
            }
            
        except Exception as e:
            logger.error(f"Evaluation pipeline failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    async def _run_batch_evaluation(self, test_queries: List[TestQuery]) -> List[EvaluationResult]:
        """Run evaluation on batch of test queries"""
        results = []
        total_queries = len(test_queries)
        
        for i, test_query in enumerate(test_queries):
            try:
                logger.info(f"Evaluating query {i+1}/{total_queries}: {test_query.query[:50]}...")
                
                # Run evaluation
                result = await self.evaluator.evaluate_query(
                    query=test_query.query,
                    expected_answer=test_query.reference_answer,
                    ground_truth_contexts=None  # Could be enhanced with actual contexts
                )
                
                # Add ground truth comparison
                result = self._enhance_with_ground_truth(result, test_query)
                
                # Save individual result
                self.evaluator.save_result(result, f"result_{i+1:03d}.json")
                self.evaluator.add_result(result)
                results.append(result)
                
                # Progress logging
                if (i + 1) % 10 == 0:
                    logger.info(f"Progress: {i+1}/{total_queries} queries evaluated")
                
            except Exception as e:
                logger.error(f"Failed to evaluate query {i+1}: {e}")
                # Create error result
                error_result = EvaluationResult(
                    query=test_query.query,
                    query_type=test_query.query_type,
                    generated_answer="",
                    retrieved_contexts=[],
                    ml_analysis={},
                    errors=[str(e)]
                )
                results.append(error_result)
        
        return results
    
    def _enhance_with_ground_truth(self, result: EvaluationResult, 
                                 test_query: TestQuery) -> EvaluationResult:
        """Enhance evaluation result with ground truth comparisons"""
        try:
            # Compare extracted drugs with expected
            extracted_drugs = result.ml_analysis.get('extracted_drugs', [])
            expected_drugs = test_query.expected_drugs
            
            if expected_drugs:
                drug_precision = len(set(extracted_drugs) & set(expected_drugs)) / max(1, len(extracted_drugs))
                drug_recall = len(set(extracted_drugs) & set(expected_drugs)) / max(1, len(expected_drugs))
                result.drug_extraction_accuracy = (drug_precision + drug_recall) / 2
            
            # Compare risk assessment with expected
            predicted_risk = result.ml_analysis.get('risk_level', '')
            expected_risk = test_query.expected_risk_level
            
            if expected_risk != 'N/A':
                risk_mapping = {'LOW': 1, 'MODERATE': 2, 'HIGH': 3}
                predicted_val = risk_mapping.get(predicted_risk, 0)
                expected_val = risk_mapping.get(expected_risk, 0)
                
                if predicted_val > 0 and expected_val > 0:
                    # Calculate risk assessment accuracy (closer is better)
                    risk_diff = abs(predicted_val - expected_val)
                    result.risk_assessment_validity = max(0.0, 1.0 - (risk_diff / 2))
            
            # Check if evidence retrieval matches expectation
            should_retrieve = test_query.should_retrieve_evidence
            did_retrieve = len(result.retrieved_contexts) > 0
            
            if should_retrieve == did_retrieve:
                result.case_retrieval_precision = min(1.0, result.case_retrieval_precision + 0.2)
            
            return result
            
        except Exception as e:
            result.errors.append(f"Ground truth comparison error: {e}")
            return result
    
    async def _generate_comprehensive_report(self, evaluation_results: List[EvaluationResult],
                                           aggregated_results: Dict[str, Any],
                                           test_queries: List[TestQuery]) -> Dict[str, Any]:
        """Generate comprehensive evaluation report"""
        
        # Performance analysis
        performance_analysis = self._analyze_performance(evaluation_results, aggregated_results)
        
        # Query type analysis
        query_type_analysis = self._analyze_by_query_type(evaluation_results, test_queries)
        
        # Medical domain analysis
        medical_analysis = self._analyze_medical_accuracy(evaluation_results)
        
        # Error analysis
        error_analysis = self._analyze_errors(evaluation_results)
        
        # Recommendations
        recommendations = self._generate_recommendations(
            performance_analysis, query_type_analysis, medical_analysis, error_analysis
        )
        
        report = {
            'evaluation_summary': {
                'total_queries': len(evaluation_results),
                'successful_evaluations': len([r for r in evaluation_results if not r.errors]),
                'evaluation_timestamp': datetime.now().isoformat(),
                'average_response_time': aggregated_results.get('average_metrics', {}).get('response_time', {}).get('mean', 0)
            },
            'performance_analysis': performance_analysis,
            'query_type_analysis': query_type_analysis,
            'medical_domain_analysis': medical_analysis,
            'error_analysis': error_analysis,
            'recommendations': recommendations,
            'detailed_metrics': aggregated_results
        }
        
        return report
    
    def _analyze_performance(self, results: List[EvaluationResult], 
                           aggregated: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze overall performance metrics"""
        metrics = aggregated.get('average_metrics', {})
        
        # Core RAG metrics
        core_metrics = {
            'faithfulness': metrics.get('faithfulness_score', {}).get('mean', 0),
            'relevancy': metrics.get('relevancy_score', {}).get('mean', 0),
            'correctness': metrics.get('correctness_score', {}).get('mean', 0),
            'context_precision': metrics.get('context_precision', {}).get('mean', 0),
            'context_recall': metrics.get('context_recall', {}).get('mean', 0),
            'answer_relevancy': metrics.get('answer_relevancy', {}).get('mean', 0)
        }
        
        # Overall RAG score (average of core metrics)
        valid_scores = [score for score in core_metrics.values() if score > 0]
        overall_rag_score = sum(valid_scores) / len(valid_scores) if valid_scores else 0
        
        # Performance categories
        performance_rating = self._get_performance_rating(overall_rag_score)
        
        return {
            'core_metrics': core_metrics,
            'overall_rag_score': overall_rag_score,
            'performance_rating': performance_rating,
            'response_time_analysis': {
                'mean': metrics.get('response_time', {}).get('mean', 0),
                'median': metrics.get('response_time', {}).get('median', 0),
                'std': metrics.get('response_time', {}).get('std', 0)
            }
        }
    
    def _analyze_by_query_type(self, results: List[EvaluationResult], 
                             test_queries: List[TestQuery]) -> Dict[str, Any]:
        """Analyze performance by query type"""
        query_type_metrics = {}
        
        # Group results by query type
        by_type = {}
        for i, result in enumerate(results):
            query_type = test_queries[i].query_type
            if query_type not in by_type:
                by_type[query_type] = []
            by_type[query_type].append(result)
        
        # Calculate metrics for each type
        for query_type, type_results in by_type.items():
            if not type_results:
                continue
                
            # Calculate averages for this query type
            metrics = {}
            metric_fields = ['faithfulness_score', 'relevancy_score', 'correctness_score',
                           'drug_extraction_accuracy', 'risk_assessment_validity']
            
            for field in metric_fields:
                values = [getattr(r, field) for r in type_results if getattr(r, field, 0) > 0]
                if values:
                    metrics[field] = {
                        'mean': sum(values) / len(values),
                        'count': len(values)
                    }
            
            query_type_metrics[query_type] = {
                'total_queries': len(type_results),
                'success_rate': len([r for r in type_results if not r.errors]) / len(type_results),
                'metrics': metrics
            }
        
        return query_type_metrics
    
    def _analyze_medical_accuracy(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """Analyze medical domain-specific accuracy"""
        medical_results = [r for r in results if r.query_type == 'specific_medical']
        
        if not medical_results:
            return {'message': 'No medical queries evaluated'}
        
        # Drug extraction analysis
        drug_accuracy_scores = [r.drug_extraction_accuracy for r in medical_results 
                               if r.drug_extraction_accuracy > 0]
        
        # Risk assessment analysis
        risk_validity_scores = [r.risk_assessment_validity for r in medical_results 
                               if r.risk_assessment_validity > 0]
        
        # Medical terminology analysis
        terminology_scores = [r.medical_terminology_score for r in medical_results 
                             if r.medical_terminology_score > 0]
        
        analysis = {
            'total_medical_queries': len(medical_results),
            'drug_extraction': {
                'mean_accuracy': sum(drug_accuracy_scores) / len(drug_accuracy_scores) if drug_accuracy_scores else 0,
                'queries_with_drugs': len(drug_accuracy_scores)
            },
            'risk_assessment': {
                'mean_validity': sum(risk_validity_scores) / len(risk_validity_scores) if risk_validity_scores else 0,
                'queries_assessed': len(risk_validity_scores)
            },
            'medical_terminology': {
                'mean_score': sum(terminology_scores) / len(terminology_scores) if terminology_scores else 0,
                'queries_evaluated': len(terminology_scores)
            }
        }
        
        return analysis
    
    def _analyze_errors(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """Analyze errors and failure modes"""
        total_results = len(results)
        results_with_errors = [r for r in results if r.errors]
        
        # Collect all errors
        all_errors = []
        for result in results_with_errors:
            all_errors.extend(result.errors)
        
        # Categorize errors
        error_categories = {
            'system_errors': [],
            'evaluation_errors': [],
            'processing_errors': [],
            'other_errors': []
        }
        
        for error in all_errors:
            error_lower = error.lower()
            if 'system' in error_lower or 'initialization' in error_lower:
                error_categories['system_errors'].append(error)
            elif 'evaluation' in error_lower or 'metric' in error_lower:
                error_categories['evaluation_errors'].append(error)
            elif 'processing' in error_lower or 'query' in error_lower:
                error_categories['processing_errors'].append(error)
            else:
                error_categories['other_errors'].append(error)
        
        return {
            'total_errors': len(all_errors),
            'error_rate': len(results_with_errors) / total_results if total_results > 0 else 0,
            'results_with_errors': len(results_with_errors),
            'error_categories': {k: len(v) for k, v in error_categories.items()},
            'sample_errors': all_errors[:10]  # First 10 errors for review
        }
    
    def _generate_recommendations(self, performance: Dict, query_types: Dict, 
                                medical: Dict, errors: Dict) -> List[str]:
        """Generate actionable recommendations based on analysis"""
        recommendations = []
        
        # Performance-based recommendations
        overall_score = performance.get('overall_rag_score', 0)
        if overall_score < 0.6:
            recommendations.append("Overall RAG performance is below acceptable threshold. Consider improving retrieval relevance and answer generation.")
        
        if performance.get('core_metrics', {}).get('faithfulness', 0) < 0.6:
            recommendations.append("Faithfulness score is low. Review context relevance and reduce hallucinations in generated answers.")
        
        # Query type recommendations
        for qtype, metrics in query_types.items():
            success_rate = metrics.get('success_rate', 0)
            if success_rate < 0.8:
                recommendations.append(f"Success rate for {qtype} queries is low ({success_rate:.1%}). Review and improve handling of this query type.")
        
        # Medical accuracy recommendations
        drug_accuracy = medical.get('drug_extraction', {}).get('mean_accuracy', 0)
        if drug_accuracy < 0.8:
            recommendations.append("Drug extraction accuracy is below target. Consider improving NLP preprocessing and drug name recognition.")
        
        risk_validity = medical.get('risk_assessment', {}).get('mean_validity', 0)
        if risk_validity < 0.7:
            recommendations.append("Risk assessment validity needs improvement. Review ML model predictions and thresholds.")
        
        # Error-based recommendations
        error_rate = errors.get('error_rate', 0)
        if error_rate > 0.1:
            recommendations.append(f"High error rate ({error_rate:.1%}). Investigate and fix common failure modes.")
        
        # System performance recommendations
        response_time = performance.get('response_time_analysis', {}).get('mean', 0)
        if response_time > 10:
            recommendations.append("Response times are high. Consider optimizing vector search and LLM inference.")
        
        if not recommendations:
            recommendations.append("System performance is good across all metrics. Continue monitoring and gradual improvements.")
        
        return recommendations
    
    def _get_performance_rating(self, score: float) -> str:
        """Get performance rating based on score"""
        if score >= 0.9:
            return "Excellent"
        elif score >= 0.8:
            return "Good"
        elif score >= 0.7:
            return "Satisfactory"
        elif score >= 0.6:
            return "Needs Improvement"
        else:
            return "Poor"
    
    async def _generate_visualizations(self, results: List[EvaluationResult],
                                     aggregated: Dict[str, Any]) -> Dict[str, str]:
        """Generate comprehensive visualizations"""
        try:
            # Convert results to DataFrame for visualization
            df = self._results_to_dataframe(results)
            
            # Generate visualizations
            viz_paths = {}
            
            # Performance overview
            viz_paths['performance_overview'] = self.visualization_generator.create_performance_overview(df, aggregated)
            
            # Metrics comparison
            viz_paths['metrics_comparison'] = self.visualization_generator.create_metrics_comparison(df)
            
            # Query type analysis
            viz_paths['query_type_analysis'] = self.visualization_generator.create_query_type_analysis(df)
            
            # Medical accuracy heatmap
            viz_paths['medical_accuracy'] = self.visualization_generator.create_medical_accuracy_heatmap(df)
            
            # Error analysis
            viz_paths['error_analysis'] = self.visualization_generator.create_error_analysis(df)
            
            # Response time distribution
            viz_paths['response_time'] = self.visualization_generator.create_response_time_analysis(df)
            
            return viz_paths
            
        except Exception as e:
            logger.error(f"Visualization generation failed: {e}")
            return {}
    
    def _results_to_dataframe(self, results: List[EvaluationResult]) -> pd.DataFrame:
        """Convert evaluation results to DataFrame for analysis"""
        data = []
        
        for result in results:
            row = {
                'query': result.query,
                'query_type': result.query_type,
                'faithfulness_score': result.faithfulness_score,
                'relevancy_score': result.relevancy_score,
                'correctness_score': result.correctness_score,
                'context_precision': result.context_precision,
                'context_recall': result.context_recall,
                'answer_relevancy': result.answer_relevancy,
                'drug_extraction_accuracy': result.drug_extraction_accuracy,
                'risk_assessment_validity': result.risk_assessment_validity,
                'medical_terminology_score': result.medical_terminology_score,
                'case_retrieval_precision': result.case_retrieval_precision,
                'temporal_consistency': result.temporal_consistency,
                'demographic_matching': result.demographic_matching,
                'response_time': result.response_time,
                'retrieval_time': result.retrieval_time,
                'generation_time': result.generation_time,
                'has_errors': len(result.errors) > 0,
                'num_contexts': len(result.retrieved_contexts),
                'answer_length': len(result.generated_answer)
            }
            data.append(row)
        
        return pd.DataFrame(data)
    
    def _save_final_report(self, report: Dict[str, Any], 
                          visualization_paths: Dict[str, str]) -> str:
        """Save final comprehensive report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"comprehensive_evaluation_report_{timestamp}.json"
        report_path = os.path.join(self.output_dir, "reports", report_filename)
        
        # Add visualization paths to report
        report['visualizations'] = visualization_paths
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Also create a markdown summary
        markdown_path = report_path.replace('.json', '.md')
        self._create_markdown_summary(report, markdown_path)
        
        logger.info(f"Final report saved: {report_path}")
        logger.info(f"Markdown summary: {markdown_path}")
        
        return report_path
    
    def _create_markdown_summary(self, report: Dict[str, Any], filepath: str):
        """Create markdown summary of the evaluation report"""
        with open(filepath, 'w') as f:
            f.write("# RAG System Evaluation Report\n\n")
            
            # Summary
            summary = report['evaluation_summary']
            f.write("## Executive Summary\n\n")
            f.write(f"- **Total Queries Evaluated**: {summary['total_queries']}\n")
            f.write(f"- **Successful Evaluations**: {summary['successful_evaluations']}\n")
            f.write(f"- **Average Response Time**: {summary['average_response_time']:.2f}s\n")
            f.write(f"- **Evaluation Date**: {summary['evaluation_timestamp']}\n\n")
            
            # Performance
            perf = report['performance_analysis']
            f.write("## Performance Analysis\n\n")
            f.write(f"- **Overall RAG Score**: {perf['overall_rag_score']:.3f}\n")
            f.write(f"- **Performance Rating**: {perf['performance_rating']}\n\n")
            
            f.write("### Core Metrics\n")
            for metric, score in perf['core_metrics'].items():
                f.write(f"- **{metric.replace('_', ' ').title()}**: {score:.3f}\n")
            f.write("\n")
            
            # Medical Analysis
            medical = report['medical_domain_analysis']
            if 'total_medical_queries' in medical:
                f.write("## Medical Domain Analysis\n\n")
                f.write(f"- **Total Medical Queries**: {medical['total_medical_queries']}\n")
                f.write(f"- **Drug Extraction Accuracy**: {medical['drug_extraction']['mean_accuracy']:.3f}\n")
                f.write(f"- **Risk Assessment Validity**: {medical['risk_assessment']['mean_validity']:.3f}\n")
                f.write(f"- **Medical Terminology Score**: {medical['medical_terminology']['mean_score']:.3f}\n\n")
            
            # Recommendations
            f.write("## Recommendations\n\n")
            for i, rec in enumerate(report['recommendations'], 1):
                f.write(f"{i}. {rec}\n")
            f.write("\n")
            
            # Visualizations
            if report.get('visualizations'):
                f.write("## Generated Visualizations\n\n")
                for viz_name, viz_path in report['visualizations'].items():
                    f.write(f"- **{viz_name.replace('_', ' ').title()}**: `{viz_path}`\n")

if __name__ == "__main__":
    async def main():
        pipeline = EvaluationPipeline()
        
        # Run complete evaluation
        result = await pipeline.run_complete_evaluation(num_test_queries=50)  # Smaller test run
        
        if result['success']:
            print("Evaluation completed successfully!")
            print(f"Report: {result['report_path']}")
            print(f"Visualizations: {len(result['visualization_paths'])} charts created")
        else:
            print(f"Evaluation failed: {result['error']}")
    
    asyncio.run(main())