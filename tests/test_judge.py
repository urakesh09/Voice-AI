import json
import pytest
from unittest.mock import MagicMock
from models.llm_judge import OllamaJudge
from metrics.similarity import SemanticSimilarityMetric

def test_similarity_scoring():
    mock_judge = MagicMock(spec=OllamaJudge)
    mock_judge.get_score.return_value = 5
    
    metric = SemanticSimilarityMetric(mock_judge)
    score = metric.score("hello", "hi")
    
    assert score == 5
    mock_judge.get_score.assert_called_once()
