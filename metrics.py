import numpy as np
from typing import List, Dict, Tuple

class RAGMetrics:
    @staticmethod
    def recall_at_k(retrieved: List[List[int]], relevant: List[List[int]], k: int) -> float:
        """Recall@k: доля релевантных документов, найденных в топ-k"""
        recalls = []
        for ret, rel in zip(retrieved, relevant):
            ret_set = set(ret[:k])
            rel_set = set(rel)
            if len(rel_set) == 0:
                continue
            recalls.append(len(ret_set & rel_set) / len(rel_set))
        return np.mean(recalls) if recalls else 0.0
    
    @staticmethod
    def mrr(retrieved: List[List[int]], relevant: List[List[int]]) -> float:
        """MRR (Mean Reciprocal Rank): среднее обратное ранжирование"""
        rr = []
        for ret, rel in zip(retrieved, relevant):
            rel_set = set(rel)
            for i, doc_id in enumerate(ret, 1):
                if doc_id in rel_set:
                    rr.append(1.0 / i)
                    break
            else:
                rr.append(0.0)
        return np.mean(rr)
    
    @staticmethod
    def precision_at_k(retrieved: List[List[int]], relevant: List[List[int]], k: int) -> float:
        """Precision@k: точность в топ-k"""
        precisions = []
        for ret, rel in zip(retrieved, relevant):
            ret_set = set(ret[:k])
            rel_set = set(rel)
            if len(ret_set) == 0:
                continue
            precisions.append(len(ret_set & rel_set) / k)
        return np.mean(precisions) if precisions else 0.0
    
    @staticmethod
    def evaluate_retrieval(queries: List[str], 
                           retrieved_docs: List[List[Dict]], 
                           ground_truth: List[List[int]]) -> Dict[str, float]:
        """
        Оценка качества поиска
        
        Args:
            queries: список запросов
            retrieved_docs: список списков результатов поиска (каждый результат - dict с ключом 'index')
            ground_truth: список списков индексов релевантных документов для каждого запроса
        """
        retrieved_indices = [[d['index'] for d in docs] for docs in retrieved_docs]
        
        metrics = {
            'MRR': RAGMetrics.mrr(retrieved_indices, ground_truth),
            'Recall@1': RAGMetrics.recall_at_k(retrieved_indices, ground_truth, 1),
            'Recall@3': RAGMetrics.recall_at_k(retrieved_indices, ground_truth, 3),
            'Recall@5': RAGMetrics.recall_at_k(retrieved_indices, ground_truth, 5),
            'Precision@1': RAGMetrics.precision_at_k(retrieved_indices, ground_truth, 1),
            'Precision@3': RAGMetrics.precision_at_k(retrieved_indices, ground_truth, 3),
            'Precision@5': RAGMetrics.precision_at_k(retrieved_indices, ground_truth, 5),
        }
        return metrics