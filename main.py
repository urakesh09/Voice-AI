"""
Voice AI Evaluator - Main Entry Point
------------------------------------
Author: [Dev]
Description: This script kicks off our evaluation pipeline. It handles the data loading, 
runs the tests through Whisper (our STT engine) and Ollama (out LLM judge), 
and then spits out a nice report.

Note: Make sure your audio files are actually in data/audio before running!
"""

import argparse
import os
import json
import logging
import requests
from tabulate import tabulate
from core.evaluator import VoiceEvalPipeline
from models.transcription import AudioTranscriber
from models.llm_judge import OllamaJudge
from models.api_judge import APIJudge

def check_ollama(url="http://localhost:11434"):
    """Handy check to see if we've actually got Ollama running before we start."""
    try:
        # Just a quick ping to the base URL
        requests.get(url, timeout=2)
        return True
    except:
        return False

def main():
    parser = argparse.ArgumentParser(description="Voice AI Eval - Let's see how well our system is doing!")
    
    # Standard paths - keeping them simple
    parser.add_argument("--audio_dir", type=str, default="data/audio", help="Folder with your recording files")
    parser.add_argument("--ground_truth", type=str, default="data/ground_truth.json", help="Our golden references")
    parser.add_argument("--output", type=str, default="data/reports/latest_report.json", help="Where to save the results")
    
    # Model choices
    parser.add_argument("--whisper", type=str, default="base", help="Model size for STT (base is usually fine)")
    parser.add_argument("--llm", type=str, default="phi3", help="Which LLM should judge the similarity?")
    
    # API Judge options (for those who can't run Ollama)
    parser.add_argument("--api-key", type=str, help="Use an API (like OpenAI or Groq) instead of local Ollama")
    parser.add_argument("--api-url", type=str, default="https://api.openai.com/v1", help="Custom API endpoint")
    parser.add_argument("--api-model", type=str, default="gpt-3.5-turbo", help="Model name if using the API judge")
    
    args = parser.parse_args()

    # I'll stick to a clean log format here
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    # 1. Figure out which judge we are using
    judge = None
    if args.api_key:
        print(f"[*] Using API Judge ({args.api_model})")
        judge = APIJudge(api_key=args.api_key, model=args.api_model, base_url=args.api_url)
    else:
        # If no API key, we try local Ollama
        if not check_ollama():
            print("\n[!] Heads up: Ollama doesn't seem to be running at localhost:11434.")
            print("[!] Tip: Either start it up or use an API key with '--api-key YOUR_KEY'.")
            print("[*] (I recommend Groq if you want a free, fast API key!)\n")
            return
        print(f"[*] Using Local Ollama Judge ({args.llm})")
        judge = OllamaJudge(model=args.llm)

    # 2. Check for our data files
    if not os.path.exists(args.ground_truth):
        print(f"\n[?] I couldn't find a ground_truth.json file at {args.ground_truth}.")
        
        # Help the user out by creating a starter file
        sample_gt = {
            "test_recording.wav": "The quick brown fox jumps over the lazy dog."
        }
        with open(args.ground_truth, 'w') as f:
            json.dump(sample_gt, f, indent=4)
        print(f"[+] No worries, I've created a template one for you. Go check it out.")
        print("[*] Just put your audio in 'data/audio/' and match the names in that JSON.\n")
        return

    # 3. Load up the references
    try:
        with open(args.ground_truth, 'r') as f:
            gt_data = json.load(f)
    except json.JSONDecodeError:
        print("[!] Ugh, it looks like your JSON file is formatted wrong. Take a quick look for missing commas!")
        return

    # 4. Map everything together
    test_cases = []
    for filename, ref_text in gt_data.items():
        audio_path = os.path.join(args.audio_dir, filename)
        if os.path.exists(audio_path):
            test_cases.append({"audio_path": audio_path, "reference": ref_text})
        else:
            # We skip missing files but let the user know
            print(f"[-] Skipping {filename} - I couldn't find it in the audio folder.")

    if not test_cases:
        print("[!] Well, didn't find any audio files to process. Double check your 'data/audio/' folder!")
        return

    print("\n" + "~"*60)
    print("   VOICE AI EVALUATION PIPELINE (v1.0)")
    print("~"*60)
    
    # 5. Let's do this!
    print(f"[*] Booting engines... (Whisper:{args.whisper})")
    try:
        # Pass in the transcriber and the judge we picked
        transcriber = AudioTranscriber(model_size=args.whisper)
        pipeline = VoiceEvalPipeline(transcriber=transcriber, judge=judge)
    except Exception as e:
        print(f"[!] Errored out while loading models: {e}")
        return
    
    print(f"[*] Analyzing {len(test_cases)} test recording(s)... hold tight.")
    report = pipeline.run_suite(test_cases, output_file=args.output)
    
    # 6. Show me the results!
    summary = report["summary"]
    if summary:
        print("\n" + "="*50)
        print("           EVALUATION RESULTS")
        print("="*50)
        
        results_table = [
            ["Tested Cases", summary.get("total_cases", 0)],
            ["Avg Time (s)", f"{summary.get('avg_latency', 0)}s"],
            ["Avg Accuracy (WER)", f"{summary.get('avg_wer', 0)}"],
            ["Hallucinations", f"{summary.get('hallucination_rate', 0) * 100}%"]
        ]
        print(tabulate(results_table, headers=["Metric", "Value"], tablefmt="simple"))
        print("="*50)
        print(f"\n[DONE] Saved the full breakdown to: {args.output}\n")
    else:
        print("\n[!] Evaluation finished, but no valid data was generated. Check your logs for errors.")

if __name__ == "__main__":
    main()
