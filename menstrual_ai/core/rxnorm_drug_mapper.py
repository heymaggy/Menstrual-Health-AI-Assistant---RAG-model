#!/usr/bin/env python3
"""
RxNorm Drug Mapper
==================

Dynamic drug normalization and extraction using RxNorm dataset.
Replaces hardcoded drug lists with flexible, comprehensive drug name mapping.
"""

import os
import csv
import pickle
import logging
from typing import Dict, List, Set, Optional
from collections import defaultdict

logger = logging.getLogger(__name__)

class RxNormDrugMapper:
    """
    Maps drug names to normalized forms using RxNorm dataset
    """
    
    def __init__(self, rxnorm_path: str = None, cache_file: str = None):
        """Initialize RxNorm drug mapper"""
        if rxnorm_path is None:
            # Auto-detect RxNorm path
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(os.path.dirname(current_dir))
            rxnorm_path = os.path.join(project_root, "data", "RxNorm_full_08042025", "rrf")
        
        self.rxnorm_path = rxnorm_path
        self.cache_file = cache_file or os.path.join(os.path.dirname(rxnorm_path), "drug_mapping_cache.pkl")
        
        # Drug mappings
        self.drug_to_concept = {}  # drug_name -> concept_id
        self.concept_to_names = defaultdict(set)  # concept_id -> set of names
        self.all_drug_names = set()  # All known drug names
        
        # Load or build mappings
        self._load_or_build_mappings()
    
    def _load_or_build_mappings(self):
        """Load cached mappings or build from RxNorm files"""
        if os.path.exists(self.cache_file):
            logger.info("Loading cached drug mappings...")
            try:
                with open(self.cache_file, 'rb') as f:
                    cache_data = pickle.load(f)
                    self.drug_to_concept = cache_data['drug_to_concept']
                    self.concept_to_names = cache_data['concept_to_names']
                    self.all_drug_names = cache_data['all_drug_names']
                logger.info(f"Loaded {len(self.all_drug_names)} drug names from cache")
                return
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}, rebuilding...")
        
        # Build mappings from RxNorm
        self._build_mappings_from_rxnorm()
        
        # Cache the results
        try:
            with open(self.cache_file, 'wb') as f:
                cache_data = {
                    'drug_to_concept': self.drug_to_concept,
                    'concept_to_names': self.concept_to_names,
                    'all_drug_names': self.all_drug_names
                }
                pickle.dump(cache_data, f)
            logger.info(f"Cached drug mappings to {self.cache_file}")
        except Exception as e:
            logger.warning(f"Failed to cache mappings: {e}")
    
    def _build_mappings_from_rxnorm(self):
        """Build drug mappings from RxNorm RXNCONSO.RRF file"""
        logger.info("Building drug mappings from RxNorm dataset...")
        
        rxnconso_file = os.path.join(self.rxnorm_path, "RXNCONSO.RRF")
        if not os.path.exists(rxnconso_file):
            logger.error(f"RxNorm file not found: {rxnconso_file}")
            return
        
        drug_concepts = set()
        
        try:
            with open(rxnconso_file, 'r', encoding='utf-8', errors='ignore') as f:
                reader = csv.reader(f, delimiter='|')
                
                for row_num, row in enumerate(reader):
                    if len(row) < 15:
                        continue
                    
                    rxcui = row[0]
                    language = row[1]
                    term_type = row[12]
                    suppress = row[16] if len(row) > 16 else ''
                    drug_name = row[14].strip()
                    
                    # Filter for English, active terms
                    if (language == 'ENG' and 
                        suppress != 'Y' and 
                        drug_name and 
                        len(drug_name) > 2):
                        
                        # Clean and normalize drug name
                        normalized_name = self._normalize_drug_name(drug_name)
                        
                        if normalized_name:
                            self.drug_to_concept[normalized_name.upper()] = rxcui
                            self.concept_to_names[rxcui].add(normalized_name.upper())
                            self.all_drug_names.add(normalized_name.upper())
                            drug_concepts.add(rxcui)
                    
                    # Progress indicator
                    if row_num % 100000 == 0:
                        logger.info(f"Processed {row_num:,} rows, found {len(self.all_drug_names):,} drug names")
        
        except Exception as e:
            logger.error(f"Error processing RxNorm file: {e}")
            return
        
        logger.info(f"Built mappings: {len(self.all_drug_names):,} drug names, {len(drug_concepts):,} concepts")
    
    def _normalize_drug_name(self, drug_name: str) -> Optional[str]:
        """Normalize drug name for consistent matching"""
        if not drug_name:
            return None
        
        # Clean the name
        cleaned = drug_name.strip()
        
        # Remove certain patterns that aren't useful for matching
        skip_patterns = [
            'preparation', 'product', 'only', 'measurement', 'substance',
            '[', ']', '(', ')', '*', '/', '\\', 
            'product containing', 'preparation containing'
        ]
        
        if any(pattern in cleaned.lower() for pattern in skip_patterns):
            return None
        
        # Skip very long names (likely complex descriptions)
        if len(cleaned) > 50:
            return None
        
        # Skip single characters or very short names
        if len(cleaned) < 3:
            return None
        
        return cleaned
    
    def extract_drugs_from_text(self, text: str) -> List[str]:
        """Extract drug names from text using RxNorm mappings"""
        if not text:
            return []
        
        text_upper = text.upper()
        found_drugs = []
        
        # Sort drug names by length (longest first) for better matching
        sorted_drugs = sorted(self.all_drug_names, key=len, reverse=True)
        
        # Find matches
        for drug_name in sorted_drugs:
            if len(drug_name) > 2 and drug_name in text_upper:
                # Check if it's a word boundary match
                import re
                pattern = r'\b' + re.escape(drug_name) + r'\b'
                if re.search(pattern, text_upper):
                    found_drugs.append(drug_name)
        
        # Remove duplicates while preserving order
        unique_drugs = []
        seen = set()
        for drug in found_drugs:
            if drug not in seen:
                unique_drugs.append(drug)
                seen.add(drug)
        
        return unique_drugs
    
    def get_drug_variations(self, drug_name: str) -> List[str]:
        """Get all name variations for a given drug"""
        drug_upper = drug_name.upper()
        
        # Get concept ID
        concept_id = self.drug_to_concept.get(drug_upper)
        if not concept_id:
            return [drug_name]
        
        # Get all names for this concept
        variations = list(self.concept_to_names.get(concept_id, {drug_upper}))
        return variations
    
    def normalize_drug_name(self, drug_name: str) -> str:
        """Get the preferred/normalized name for a drug"""
        drug_upper = drug_name.upper()
        
        # If we have this exact name, return it
        if drug_upper in self.all_drug_names:
            return drug_upper
        
        # Try to find a close match
        for known_drug in self.all_drug_names:
            if drug_upper in known_drug or known_drug in drug_upper:
                return known_drug
        
        # Return original if no match found
        return drug_upper
    
    def get_stats(self) -> Dict:
        """Get statistics about the drug mappings"""
        return {
            'total_drug_names': len(self.all_drug_names),
            'total_concepts': len(self.concept_to_names),
            'average_names_per_concept': len(self.all_drug_names) / max(1, len(self.concept_to_names))
        }


def test_rxnorm_mapper():
    """Test the RxNorm drug mapper"""
    print("Testing RxNorm Drug Mapper")
    print("=" * 50)
    
    mapper = RxNormDrugMapper()
    
    # Print stats
    stats = mapper.get_stats()
    print(f"Loaded {stats['total_drug_names']:,} drug names")
    print(f"Covering {stats['total_concepts']:,} concepts")
    print(f"Average {stats['average_names_per_concept']:.1f} names per concept")
    
    # Test drug extraction
    test_queries = [
        "I take Mirena IUD and Zoloft for depression",
        "Does paracetamol affect menstruation?", 
        "Birth control pills side effects",
        "Levothyroxine and irregular periods"
    ]
    
    for query in test_queries:
        drugs = mapper.extract_drugs_from_text(query)
        print(f"\nQuery: {query}")
        print(f"Extracted drugs: {drugs}")
        
        # Show variations for first drug
        if drugs:
            variations = mapper.get_drug_variations(drugs[0])
            print(f"Variations of '{drugs[0]}': {variations[:5]}...")  # Show first 5


if __name__ == "__main__":
    test_rxnorm_mapper()