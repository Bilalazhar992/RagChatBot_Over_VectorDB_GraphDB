"""
Dynamic relationship normalization using semantic similarity
"""

from typing import Dict, List, Set
from collections import defaultdict
import re


class DynamicRelationshipNormalizer:
    """
    Dynamically normalizes relationships based on semantic similarity
    instead of hard-coded mappings
    """
    
    def __init__(self):
        # Track all unique relationships seen
        self.relationship_clusters: Dict[str, List[str]] = defaultdict(list)
        self.canonical_relations: Dict[str, str] = {}
        
        # Common patterns for grouping (flexible, pattern-based)
        self.semantic_patterns = {
            r'(work|employ|job)': 'EMPLOYMENT',
            r'(found|create|establish|start)': 'CREATION',
            r'(locate|based|headquarter|situate)': 'LOCATION',
            r'(own|possess|control)': 'OWNERSHIP',
            r'(ceo|chief|head|lead|direct)': 'LEADERSHIP',
            r'(invest|fund|financ)': 'FINANCIAL',
            r'(product|manufactur|develop|build)': 'PRODUCTION',
            r'(partner|collaborat|ally)': 'PARTNERSHIP',
            r'(acquir|buy|purchase|merge)': 'ACQUISITION',
            r'(born|birth)': 'BIRTH',
            r'(educat|study|graduate|attend)': 'EDUCATION',
        }
    
    def normalize(self, relation: str) -> str:
        """
        Normalize relationship using pattern matching and clustering
        """
        if not relation:
            return "RELATED"
        
        # Clean the relation
        relation = relation.strip().upper()
        
        # Check if we've seen this exact relation before
        if relation in self.canonical_relations:
            return self.canonical_relations[relation]
        
        # Try to match with semantic patterns
        canonical = self._find_semantic_match(relation)
        
        if canonical:
            # Remember this normalization
            self.canonical_relations[relation] = canonical
            self.relationship_clusters[canonical].append(relation)
            return canonical
        
        # If no pattern match, use the relation as-is
        # (but clean it up)
        cleaned = self._clean_relation(relation)
        self.canonical_relations[relation] = cleaned
        return cleaned
    
    def _find_semantic_match(self, relation: str) -> str:
        """
        Find semantic category using pattern matching
        """
        relation_lower = relation.lower()
        
        for pattern, category in self.semantic_patterns.items():
            if re.search(pattern, relation_lower):
                # Make it directional if needed
                if 'by' in relation_lower or 'of' in relation_lower:
                    return f"{category}_BY"
                elif 'at' in relation_lower or 'in' in relation_lower:
                    return f"{category}_AT"
                else:
                    return category
        
        return None
    
    def _clean_relation(self, relation: str) -> str:
        """
        Clean up relationship name
        """
        # Remove common prepositions from the end
        relation = re.sub(r'_(BY|OF|AT|IN|FOR|WITH)$', '', relation)
        
        # Replace multiple underscores
        relation = re.sub(r'_+', '_', relation)
        
        # Remove leading/trailing underscores
        relation = relation.strip('_')
        
        return relation
    
    def get_cluster_stats(self) -> Dict[str, List[str]]:
        """
        Get statistics on relationship clustering
        Useful for debugging and understanding your graph
        """
        return dict(self.relationship_clusters)


# Global instance
_normalizer = None

def get_normalizer() -> DynamicRelationshipNormalizer:
    global _normalizer
    if _normalizer is None:
        _normalizer = DynamicRelationshipNormalizer()
    return _normalizer