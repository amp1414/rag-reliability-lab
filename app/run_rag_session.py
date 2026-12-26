"""Run multiple LangGraph questions using one persistent GPU verifier process."""
import sys
import time

from rag_graph import build_rag_graph
from verifier_client import PersistentVerifier


if __name__ == "__main__":
    questions = sys.argv[1:] or [
        "Why did the project use QLoRA?",
        "What was the trained verifier's macro-F1?",
    ]

    with PersistentVerifier(timeout_seconds=180) as verifier:
        graph = build_rag_graph(verifier_client=verifier)
        for question in questions:
            started = time.perf_counter()
            result = graph.invoke({"question": question})
            elapsed = time.perf_counter() - started
            print(f"\nQUESTION: {question}")
            print(f"\nRETRIEVED PASSAGES: {result.get('retrieved_count')}")
            print(f"VERIFIER: {result.get('label')}")
            print(f"DECISION: {result.get('decision')}")
            print(f"OUTCOME: {result.get('outcome')}")
            print(f"INPUT TOKENS: {result.get('input_tokens', 'n/a')}")
            print(f"FINAL OUTPUT: {result.get('final_answer')}")
            if result.get("error"):
                print(f"ERROR: {result['error']}")
            print(f"QUESTION WALL TIME: {elapsed:.2f}s")
