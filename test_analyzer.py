import unittest
import os
import json
from analyzer import (
    calculate_text_similarity_fallback,
    analyze_semantic_understanding,
    analyze_speech_fluency,
    get_overall_assessment
)

class TestVBCUABackend(unittest.TestCase):
    
    def setUp(self):
        # Sample concept format based on reference_concepts.json
        self.sample_concept = {
            "title": "Machine Learning",
            "description": "Subset of AI learning from data patterns.",
            "definition": "Machine learning is a subfield of artificial intelligence that involves training algorithms on data so they can learn patterns and make predictions or decisions without being explicitly programmed. It involves concepts like supervised learning, unsupervised learning, reinforcement learning.",
            "keywords": ["supervised", "unsupervised", "data", "algorithm", "training", "patterns", "predictions"]
        }
        
    def test_text_similarity_fallback(self):
        """Test the backup text similarity overlap calculation."""
        text1 = "Machine learning involves training models on datasets to find patterns."
        text2 = "Machine learning involves training algorithms on data to learn patterns."
        
        sim = calculate_text_similarity_fallback(text1, text2)
        # Should be a float value between 0 and 1
        self.assertTrue(0.0 <= sim <= 1.0)
        self.assertGreater(sim, 0.2) # significant overlap
        
        # Test empty inputs
        self.assertEqual(calculate_text_similarity_fallback("", ""), 0.0)

    def test_analyze_semantic_understanding(self):
        """Test semantic score evaluation and keyword coverage checking."""
        user_transcript = (
            "Well, machine learning is a part of AI. We do training on data and we use supervised "
            "and unsupervised algorithms to find patterns and make predictions."
        )
        
        results = analyze_semantic_understanding(user_transcript, self.sample_concept)
        
        self.assertIn("semantic_score", results)
        self.assertIn("keyword_coverage_score", results)
        self.assertIn("matched_keywords", results)
        self.assertIn("missing_keywords", results)
        
        # Supervised, unsupervised, data, training, patterns, predictions should be matched
        self.assertTrue(len(results["matched_keywords"]) > 0)
        self.assertGreater(results["semantic_score"], 40.0)

    def test_analyze_speech_fluency_mock(self):
        """Test speech fluency features when using mock/missing audio."""
        # Using a mock audio file path to trigger mock fallback inside analysis
        transcript = "So... machine learning is like, um, training models on data. Basically, yes. Uh, correct."
        
        results = analyze_speech_fluency(None, transcript)
        
        self.assertTrue(results["is_mocked_audio"])
        self.assertEqual(results["word_count"], 14)
        self.assertGreater(results["total_fillers"], 0)
        self.assertIn("um", results["filler_counts"])
        self.assertIn("like", results["filler_counts"])
        self.assertIn("uh", results["filler_counts"])
        self.assertTrue(10.0 <= results["fluency_score"] <= 100.0)

    def test_overall_assessment(self):
        """Test overall final grade and qualitative text mapping."""
        semantic_results = {
            "semantic_score": 85.0,
            "raw_similarity_score": 82.0,
            "keyword_coverage_score": 90.0,
            "matched_keywords": ["supervised", "data"],
            "missing_keywords": ["unsupervised"]
        }
        
        fluency_results = {
            "fluency_score": 75.0,
            "words_per_minute": 130.0,
            "total_fillers": 2,
            "pause_ratio": 0.15
        }
        
        overall = get_overall_assessment(semantic_results, fluency_results)
        
        # Weighted overall score = 85*0.7 + 75*0.3 = 59.5 + 22.5 = 82.0
        self.assertEqual(overall["overall_score"], 82.0)
        self.assertEqual(overall["comprehension_level"], "Strong Understanding")
        self.assertIn("Excellent", overall["qualitative_feedback"])

if __name__ == "__main__":
    unittest.main()
