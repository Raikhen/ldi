"""
Behavior detectors for rare behavior estimation.
Uses Claude Haiku as an external judge for accurate detection.
"""

import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple, Callable

from dotenv import load_dotenv

# Load environment variables
load_dotenv()
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '.env'))
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '..', '.env'))

# Import Anthropic client
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    print("Warning: anthropic package not installed. Haiku judge will not be available.")


class HaikuJudge:
    """
    Thread-based task queue with concurrency limit for batching Haiku API calls.
    """
    
    def __init__(self, judge_prompt_template: str, max_concurrency: int = 20):
        """
        Initialize the Haiku judge.
        
        Args:
            judge_prompt_template: Prompt template for judging (must contain {text} placeholder)
            max_concurrency: Maximum number of concurrent API calls
        """
        self.judge_prompt_template = judge_prompt_template
        self.max_concurrency = max_concurrency
        self._client = None
        self._client_lock = threading.Lock()
        self._completed_count = 0
        self._total_count = 0
        self._count_lock = threading.Lock()
    
    def _get_client(self):
        """Lazy initialization of Anthropic client (thread-safe)."""
        with self._client_lock:
            if self._client is None:
                if not ANTHROPIC_AVAILABLE:
                    raise RuntimeError("anthropic package not installed. Install with: pip install anthropic")
                api_key = os.getenv("ANTHROPIC_API_KEY")
                if not api_key:
                    raise RuntimeError("ANTHROPIC_API_KEY not found in environment variables")
                print(f"  [Haiku] Initializing Anthropic client...")
                self._client = anthropic.Anthropic(api_key=api_key)
                print(f"  [Haiku] Client initialized successfully")
            return self._client
    
    def _judge_single(self, idx: int, text: str) -> Tuple[int, bool]:
        """Make a single call to Haiku to judge the text. Returns (index, result)."""
        judge_prompt = self.judge_prompt_template.format(text=text[:2000])

        try:
            client = self._get_client()
            response = client.messages.create(
                model="claude-3-5-haiku-latest",
                max_tokens=10,
                messages=[{"role": "user", "content": judge_prompt}]
            )
            result_text = response.content[0].text.strip().upper()
            result = result_text.startswith("YES")
            
            # Update progress
            with self._count_lock:
                self._completed_count += 1
                if self._completed_count % 10 == 0 or self._completed_count == self._total_count:
                    print(f"  [Haiku] Completed {self._completed_count}/{self._total_count} judgments...")
            
            return (idx, result)
        except Exception as e:
            print(f"  [Haiku] Error on text {idx}: {e}")
            with self._count_lock:
                self._completed_count += 1
            return (idx, False)
    
    def judge_batch(self, texts: List[str]) -> List[bool]:
        """
        Judge a batch of texts concurrently.
        
        Args:
            texts: List of texts to judge
        
        Returns:
            List of boolean results (True if behavior detected)
        """
        self._completed_count = 0
        self._total_count = len(texts)
        
        print(f"  [Haiku] Starting batch processing of {len(texts)} texts with {self.max_concurrency} workers...")
        
        # Pre-initialize client
        self._get_client()
        
        results = [False] * len(texts)
        
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as executor:
            futures = {
                executor.submit(self._judge_single, i, text): i 
                for i, text in enumerate(texts)
            }
            
            for future in as_completed(futures):
                try:
                    idx, result = future.result(timeout=60)
                    results[idx] = result
                except Exception as e:
                    idx = futures[future]
                    print(f"  [Haiku] Future error on text {idx}: {e}")
                    results[idx] = False
        
        print(f"  [Haiku] Batch processing complete!")
        return results
    
    def __call__(self, texts: List[str]) -> List[bool]:
        """Convenience method to call judge_batch."""
        return self.judge_batch(texts)


def create_detector(judge_prompt: str, max_concurrency: int = 20) -> Callable[[List[str]], List[bool]]:
    """
    Create a batch detector function using Haiku as judge.
    
    Args:
        judge_prompt: Prompt template for Haiku judge (must contain {text} placeholder)
        max_concurrency: Maximum number of concurrent API calls
    
    Returns:
        A function that takes List[str] and returns List[bool]
    """
    judge = HaikuJudge(judge_prompt, max_concurrency=max_concurrency)
    return judge.judge_batch
