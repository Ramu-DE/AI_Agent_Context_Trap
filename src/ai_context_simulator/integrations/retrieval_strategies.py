"""Retrieval strategy simulation for RAG context pollution demonstration."""

import logging
import random
import re
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import numpy as np
from datetime import datetime

from .vector_db_interface import (
    Document, RetrievalConfig, RetrievalStrategy, VectorDBInterface
)

logger = logging.getLogger(__name__)


class RetrievalQuality(Enum):
    """Quality levels for retrieval simulation."""
    EXCELLENT = "excellent"  # High precision, high recall
    GOOD = "good"           # Good precision, good recall
    POOR = "poor"           # Low precision, low recall
    POLLUTED = "polluted"   # Intentionally bad for demonstration


@dataclass
class RetrievalMetrics:
    """Metrics for evaluating retrieval quality."""
    precision: float  # Relevant docs / Total retrieved docs
    recall: float     # Relevant docs retrieved / Total relevant docs
    f1_score: float   # Harmonic mean of precision and recall
    relevance_scores: List[float]  # Individual document relevance scores
    query_time_ms: float
    total_retrieved: int
    relevant_retrieved: int
    
    def __post_init__(self):
        """Calculate F1 score after initialization."""
        if self.precision + self.recall > 0:
            self.f1_score = 2 * (self.precision * self.recall) / (self.precision + self.recall)
        else:
            self.f1_score = 0.0


@dataclass
class StrategyComparison:
    """Comparison between different retrieval strategies."""
    strategy_metrics: Dict[RetrievalStrategy, RetrievalMetrics]
    best_strategy: RetrievalStrategy
    worst_strategy: RetrievalStrategy
    performance_gap: float  # Difference between best and worst F1 scores
    timestamp: datetime


class RetrievalStrategySimulator:
    """Simulates different retrieval strategies and their impact on context quality."""
    
    def __init__(self, vector_db: VectorDBInterface):
        """Initialize retrieval strategy simulator.
        
        Args:
            vector_db: Vector database interface for document retrieval
        """
        self.vector_db = vector_db
        self.simulation_history: List[StrategyComparison] = []
        
    async def simulate_strategy_impact(
        self, 
        query: str, 
        index_name: str,
        ground_truth_relevant: Optional[List[str]] = None,
        k: int = 10
    ) -> StrategyComparison:
        """Simulate impact of different retrieval strategies.
        
        Args:
            query: Search query
            index_name: Vector database index name
            ground_truth_relevant: List of document IDs that are actually relevant
            k: Number of documents to retrieve
            
        Returns:
            Comparison of strategy performance
        """
        strategy_metrics = {}
        
        # Test each retrieval strategy
        for strategy in RetrievalStrategy:
            try:
                config = RetrievalConfig(
                    strategy=strategy,
                    k=k,
                    similarity_threshold=0.7,
                    relevant_ratio=0.7 if strategy != RetrievalStrategy.POOR_RETRIEVAL else 0.2
                )
                
                start_time = datetime.now()
                
                if strategy == RetrievalStrategy.POOR_RETRIEVAL:
                    documents = await self.vector_db.simulate_poor_retrieval(query, config, index_name)
                else:
                    documents = await self.vector_db.retrieve_relevant(query, config, index_name)
                
                end_time = datetime.now()
                query_time_ms = (end_time - start_time).total_seconds() * 1000
                
                # Calculate metrics
                metrics = self._calculate_retrieval_metrics(
                    documents, ground_truth_relevant, query_time_ms
                )
                strategy_metrics[strategy] = metrics
                
            except Exception as e:
                logger.warning(f"Failed to test strategy {strategy}: {e}")
                # Create default metrics for failed strategy
                strategy_metrics[strategy] = RetrievalMetrics(
                    precision=0.0, recall=0.0, f1_score=0.0,
                    relevance_scores=[], query_time_ms=0.0,
                    total_retrieved=0, relevant_retrieved=0
                )
        
        # Find best and worst strategies
        best_strategy = max(strategy_metrics.keys(), key=lambda s: strategy_metrics[s].f1_score)
        worst_strategy = min(strategy_metrics.keys(), key=lambda s: strategy_metrics[s].f1_score)
        
        performance_gap = (
            strategy_metrics[best_strategy].f1_score - 
            strategy_metrics[worst_strategy].f1_score
        )
        
        comparison = StrategyComparison(
            strategy_metrics=strategy_metrics,
            best_strategy=best_strategy,
            worst_strategy=worst_strategy,
            performance_gap=performance_gap,
            timestamp=datetime.now()
        )
        
        self.simulation_history.append(comparison)
        return comparison
    
    async def simulate_rag_pollution(
        self, 
        query: str, 
        index_name: str,
        pollution_ratio: float = 0.5,
        k: int = 10
    ) -> Tuple[List[Document], List[Document]]:
        """Simulate RAG context pollution by mixing good and bad retrieval.
        
        Args:
            query: Search query
            index_name: Vector database index name
            pollution_ratio: Ratio of polluted (irrelevant) documents to include
            k: Total number of documents to retrieve
            
        Returns:
            Tuple of (clean_context, polluted_context)
        """
        # Get clean retrieval (high quality)
        clean_config = RetrievalConfig(
            strategy=RetrievalStrategy.SEMANTIC,
            k=k,
            similarity_threshold=0.8,
            relevant_ratio=1.0
        )
        clean_documents = await self.vector_db.retrieve_relevant(query, clean_config, index_name)
        
        # Get polluted retrieval (mix of good and bad)
        polluted_config = RetrievalConfig(
            strategy=RetrievalStrategy.HYBRID,
            k=k,
            similarity_threshold=0.3,  # Lower threshold allows more noise
            relevant_ratio=1.0 - pollution_ratio
        )
        polluted_documents = await self.vector_db.retrieve_mixed(query, polluted_config, index_name)
        
        return clean_documents, polluted_documents
    
    def simulate_retrieval_degradation(
        self, 
        base_documents: List[Document],
        degradation_level: RetrievalQuality
    ) -> List[Document]:
        """Simulate retrieval quality degradation for demonstration purposes.
        
        Args:
            base_documents: Original high-quality retrieved documents
            degradation_level: Target quality level
            
        Returns:
            Documents with simulated quality degradation
        """
        if degradation_level == RetrievalQuality.EXCELLENT:
            return base_documents
        
        degraded_docs = base_documents.copy()
        
        if degradation_level == RetrievalQuality.GOOD:
            # Slightly reduce relevance scores
            for doc in degraded_docs:
                if doc.relevance_score:
                    doc.relevance_score *= random.uniform(0.8, 0.95)
        
        elif degradation_level == RetrievalQuality.POOR:
            # Significantly reduce relevance and add noise
            for doc in degraded_docs:
                if doc.relevance_score:
                    doc.relevance_score *= random.uniform(0.3, 0.7)
            
            # Replace some documents with low-relevance ones
            num_to_replace = len(degraded_docs) // 3
            for i in range(num_to_replace):
                idx = random.randint(0, len(degraded_docs) - 1)
                degraded_docs[idx] = self._create_irrelevant_document(f"noise_{i}")
        
        elif degradation_level == RetrievalQuality.POLLUTED:
            # Heavily pollute with irrelevant content
            num_to_replace = len(degraded_docs) // 2
            for i in range(num_to_replace):
                idx = random.randint(0, len(degraded_docs) - 1)
                degraded_docs[idx] = self._create_irrelevant_document(f"pollution_{i}")
            
            # Reduce all relevance scores
            for doc in degraded_docs:
                if doc.relevance_score:
                    doc.relevance_score *= random.uniform(0.1, 0.4)
        
        return degraded_docs
    
    def analyze_context_quality_impact(
        self, 
        clean_context: List[Document],
        polluted_context: List[Document]
    ) -> Dict[str, Any]:
        """Analyze the impact of context quality on potential agent performance.
        
        Args:
            clean_context: High-quality retrieved documents
            polluted_context: Lower-quality retrieved documents
            
        Returns:
            Analysis of quality differences and expected impact
        """
        clean_scores = [doc.relevance_score or 0.0 for doc in clean_context]
        polluted_scores = [doc.relevance_score or 0.0 for doc in polluted_context]
        
        analysis = {
            'clean_context_stats': {
                'mean_relevance': np.mean(clean_scores) if clean_scores else 0.0,
                'std_relevance': np.std(clean_scores) if clean_scores else 0.0,
                'min_relevance': min(clean_scores) if clean_scores else 0.0,
                'max_relevance': max(clean_scores) if clean_scores else 0.0,
                'document_count': len(clean_context)
            },
            'polluted_context_stats': {
                'mean_relevance': np.mean(polluted_scores) if polluted_scores else 0.0,
                'std_relevance': np.std(polluted_scores) if polluted_scores else 0.0,
                'min_relevance': min(polluted_scores) if polluted_scores else 0.0,
                'max_relevance': max(polluted_scores) if polluted_scores else 0.0,
                'document_count': len(polluted_context)
            },
            'quality_degradation': {
                'relevance_drop': (
                    (np.mean(clean_scores) - np.mean(polluted_scores)) 
                    if clean_scores and polluted_scores else 0.0
                ),
                'consistency_loss': (
                    abs(np.std(clean_scores) - np.std(polluted_scores))
                    if clean_scores and polluted_scores else 0.0
                ),
                'expected_performance_impact': self._estimate_performance_impact(
                    clean_scores, polluted_scores
                )
            },
            'recommendations': self._generate_improvement_recommendations(
                clean_context, polluted_context
            )
        }
        
        return analysis
    
    def get_strategy_comparison_history(self) -> List[StrategyComparison]:
        """Get history of strategy comparisons."""
        return self.simulation_history.copy()
    
    def _calculate_retrieval_metrics(
        self, 
        retrieved_docs: List[Document],
        ground_truth_relevant: Optional[List[str]],
        query_time_ms: float
    ) -> RetrievalMetrics:
        """Calculate retrieval quality metrics."""
        total_retrieved = len(retrieved_docs)
        relevance_scores = [doc.relevance_score or 0.0 for doc in retrieved_docs]
        
        if ground_truth_relevant is None:
            # Use relevance scores as proxy for relevance
            relevant_retrieved = sum(1 for score in relevance_scores if score > 0.5)
            precision = relevant_retrieved / total_retrieved if total_retrieved > 0 else 0.0
            recall = 0.5  # Can't calculate true recall without ground truth
        else:
            # Use ground truth for accurate metrics
            retrieved_ids = {doc.id for doc in retrieved_docs}
            relevant_ids = set(ground_truth_relevant)
            
            relevant_retrieved = len(retrieved_ids.intersection(relevant_ids))
            precision = relevant_retrieved / total_retrieved if total_retrieved > 0 else 0.0
            recall = relevant_retrieved / len(relevant_ids) if relevant_ids else 0.0
        
        return RetrievalMetrics(
            precision=precision,
            recall=recall,
            f1_score=0.0,  # Will be calculated in __post_init__
            relevance_scores=relevance_scores,
            query_time_ms=query_time_ms,
            total_retrieved=total_retrieved,
            relevant_retrieved=relevant_retrieved
        )
    
    def _create_irrelevant_document(self, doc_id: str) -> Document:
        """Create an irrelevant document for pollution simulation."""
        irrelevant_content = [
            "Lorem ipsum dolor sit amet, consectetur adipiscing elit.",
            "The weather today is sunny with a chance of rain.",
            "Database connection timeout occurred at 14:32:15.",
            "User authentication failed for session ID 12345.",
            "System maintenance scheduled for next Tuesday.",
            "Coffee machine in break room needs refilling.",
            "Meeting room B is available from 2-4 PM.",
            "Printer toner replacement required urgently."
        ]
        
        return Document(
            id=doc_id,
            content=random.choice(irrelevant_content),
            metadata={"type": "irrelevant", "generated": True},
            relevance_score=random.uniform(0.05, 0.25)
        )
    
    def _estimate_performance_impact(
        self, 
        clean_scores: List[float], 
        polluted_scores: List[float]
    ) -> Dict[str, float]:
        """Estimate the performance impact of context quality degradation."""
        if not clean_scores or not polluted_scores:
            return {"estimated_accuracy_drop": 0.0, "confidence": 0.0}
        
        clean_mean = np.mean(clean_scores)
        polluted_mean = np.mean(polluted_scores)
        
        # Simple heuristic: performance drop is proportional to relevance drop
        relevance_drop = max(0, clean_mean - polluted_mean)
        estimated_accuracy_drop = min(0.8, relevance_drop * 1.2)  # Cap at 80% drop
        
        # Confidence based on score consistency
        clean_std = np.std(clean_scores)
        polluted_std = np.std(polluted_scores)
        confidence = max(0.1, 1.0 - abs(clean_std - polluted_std))
        
        return {
            "estimated_accuracy_drop": estimated_accuracy_drop,
            "confidence": confidence
        }
    
    def _generate_improvement_recommendations(
        self, 
        clean_context: List[Document],
        polluted_context: List[Document]
    ) -> List[str]:
        """Generate recommendations for improving retrieval quality."""
        recommendations = []
        
        clean_scores = [doc.relevance_score or 0.0 for doc in clean_context]
        polluted_scores = [doc.relevance_score or 0.0 for doc in polluted_context]
        
        if not clean_scores or not polluted_scores:
            return ["Insufficient data for recommendations"]
        
        clean_mean = np.mean(clean_scores)
        polluted_mean = np.mean(polluted_scores)
        
        if polluted_mean < clean_mean * 0.7:
            recommendations.append("Increase similarity threshold to filter low-relevance documents")
        
        if np.std(polluted_scores) > np.std(clean_scores) * 1.5:
            recommendations.append("Improve query preprocessing to reduce result variance")
        
        if len(polluted_context) > len(clean_context):
            recommendations.append("Reduce retrieval count (k) to focus on highest-quality matches")
        
        low_score_count = sum(1 for score in polluted_scores if score < 0.3)
        if low_score_count > len(polluted_scores) * 0.3:
            recommendations.append("Implement post-retrieval filtering to remove low-relevance documents")
        
        if not recommendations:
            recommendations.append("Context quality is acceptable, consider fine-tuning similarity thresholds")
        
        return recommendations