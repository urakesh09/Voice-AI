import time
import json
import os
import logging
from typing import List, Dict
from datetime import datetime

from models.transcription import AudioTranscriber
from models.llm_judge import OllamaJudge
from metrics.wer import calculate_wer
from metrics.similarity import SemanticSimilarityMetric
from metrics.hallucination import HallucinationMetric

logger = logging.getLogger(__name__)

class VoiceEvalPipeline:
    def __init__(self, transcriber=None, judge=None):
        """
        You can pass in your own transcriber and judge here.
        If you don't, we'll try to use the defaults (Whisper + Ollama).
        """
        self.transcriber = transcriber or AudioTranscriber()
        self.judge = judge or OllamaJudge()
        
        self.similarity_metric = SemanticSimilarityMetric(self.judge)
        self.hallucination_metric = HallucinationMetric(self.judge)

    def evaluate_case(self, audio_path: str, reference_text: str) -> Dict:
        """
        Runs a single evaluation pass. We track latency here 
        manually based on the wall clock.
        """
        start_time = time.time()
        
        # Step 1: Fire off the transcription
        try:
            transcript = self.transcriber.transcribe(audio_path)
            # Log the transcript so we can see what's going on
            logger.info(f"Transcript: '{transcript}'")
        except Exception as e:
            logger.error(f"Ouch, transcription failed for {audio_path}: {e}")
            return {"error": str(e)}
            
        # Step 2: Crunch the numbers
        # We look at WER, Semantic meaning, and Hallucinations separately.
        logger.info("Computing metrics...")
        wer = calculate_wer(reference_text, transcript)
        sim_score = self.similarity_metric.score(reference_text, transcript)
        is_hallucinating = self.hallucination_metric.is_hallucinated(reference_text, transcript)
        
        # End-to-end latency includes transcription + LLM judging
        latency = time.time() - start_time
        
        return {
            "audio_file": os.path.basename(audio_path),
            "reference": reference_text,
            "transcript": transcript,
            "metrics": {
                "latency_sec": round(latency, 2),
                "wer": round(wer, 4),
                "semantic_similarity": sim_score,
                "hallucination_detected": is_hallucinating
            }
        }

    def run_suite(self, test_cases: List[Dict], output_file: str = None):
        """
        Runs evaluation across a suite of test cases.
        """
        results = []
        for case in test_cases:
            logger.info(f"Processing case: {case['audio_path']}")
            result = self.evaluate_case(case["audio_path"], case["reference"])
            results.append(result)
            
        report = {
            "timestamp": datetime.now().isoformat(),
            "summary": self._calculate_summary(results),
            "details": results
        }
        
        if output_file:
            with open(output_file, "w") as f:
                json.dump(report, f, indent=4)
            logger.info(f"Report saved to {output_file}")
            
        return report

    def _calculate_summary(self, results: List[Dict]) -> Dict:
        valid_results = [r for r in results if "error" not in r]
        if not valid_results:
            return {}
            
        count = len(valid_results)
        return {
            "total_cases": count,
            "avg_latency": round(sum(r["metrics"]["latency_sec"] for r in valid_results) / count, 3),
            "avg_wer": round(sum(r["metrics"]["wer"] for r in valid_results) / count, 4),
            "hallucination_rate": round(sum(1 for r in valid_results if r["metrics"]["hallucination_detected"]) / count, 2)
        }
