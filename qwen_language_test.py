
import requests
import pandas as pd
import time
import json
import os
from datetime import datetime

# ---------------- SETTINGS ----------------

MODEL = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434/api/generate"

OUTPUT_DIR = "qwen_language_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Two test questions per language.
# Expected answers are used for basic keyword-based checking.
TESTS = [
    {
        "language": "English",
        "prompt": "What is the capital of France? Reply with only the city name.",
        "expected": ["paris"]
    },
    {
        "language": "English",
        "prompt": "What is 5 plus 7? Reply with only the number.",
        "expected": ["12"]
    },
    {
        "language": "Urdu",
        "prompt": "فرانس کا دارالحکومت کیا ہے؟ صرف شہر کا نام لکھیں۔",
        "expected": ["پیرس", "paris"]
    },
    {
        "language": "Urdu",
        "prompt": "پانچ اور سات کو جمع کریں۔ صرف جواب لکھیں۔",
        "expected": ["12", "۱۲"]
    },
    {
        "language": "Spanish",
        "prompt": "¿Cuál es la capital de Francia? Responde solo con el nombre de la ciudad.",
        "expected": ["parís", "paris"]
    },
    {
        "language": "Spanish",
        "prompt": "¿Cuánto es cinco más siete? Responde solo con el número.",
        "expected": ["12"]
    },
    {
        "language": "French",
        "prompt": "Quelle est la capitale de la France ? Répondez uniquement avec le nom de la ville.",
        "expected": ["paris"]
    },
    {
        "language": "French",
        "prompt": "Combien font cinq plus sept ? Répondez uniquement avec le nombre.",
        "expected": ["12"]
    }
]

def ask_model(prompt):
    start = time.perf_counter()

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_predict": 80
            }
        },
        timeout=900
    )

    response.raise_for_status()
    data = response.json()

    elapsed = time.perf_counter() - start

    answer = data.get("response", "").strip()

    # Ollama provides generation timing in nanoseconds.
    generation_seconds = (
        data.get("eval_duration", 0) / 1_000_000_000
    )
    prompt_seconds = (
        data.get("prompt_eval_duration", 0) / 1_000_000_000
    )
    generated_tokens = data.get("eval_count", 0)

    tokens_per_second = (
        generated_tokens / generation_seconds
        if generation_seconds > 0 else 0
    )

    return {
        "answer": answer,
        "total_seconds": round(elapsed, 3),
        "generation_seconds": round(generation_seconds, 3),
        "prompt_seconds": round(prompt_seconds, 3),
        "generated_tokens": generated_tokens,
        "tokens_per_second": round(tokens_per_second, 3)
    }

def check_answer(answer, expected):
    normalized = answer.strip().lower()
    return any(
        item.lower() in normalized
        for item in expected
    )

def main():
    # Confirm Ollama is reachable before testing.
    try:
        r = requests.get(
            "http://localhost:11434/api/tags",
            timeout=10
        )
        r.raise_for_status()
        available = [
            m.get("name", "")
            for m in r.json().get("models", [])
        ]
    except Exception as e:
        print("Cannot connect to Ollama.")
        print("Open Ollama and check localhost:11434.")
        print("Error:", e)
        return

    if not any(MODEL == name or MODEL + ":latest" == name
               for name in available):
        print("Model not found:", MODEL)
        print("Installed models:", available)
        print("Update MODEL in the script to an installed name.")
        return

    results = []

    print("Model:", MODEL)
    print("Starting multilingual CPU evaluation...")
    print("First response may take longer while the model loads.")

    for index, test in enumerate(TESTS, start=1):
        print(
            f"\n[{index}/{len(TESTS)}] "
            f"Testing {test['language']}..."
        )

        try:
            metrics = ask_model(test["prompt"])
            correct = check_answer(
                metrics["answer"],
                test["expected"]
            )

            row = {
                "language": test["language"],
                "question": test["prompt"],
                "expected": " | ".join(test["expected"]),
                "answer": metrics["answer"],
                "correct": correct,
                **metrics
            }
            results.append(row)

            print("Answer:", metrics["answer"])
            print("Correct:", correct)
            print("Total seconds:", metrics["total_seconds"])
            print("Generation seconds:", metrics["generation_seconds"])
            print("Tokens/second:", metrics["tokens_per_second"])

        except Exception as e:
            print("Test failed:", e)
            results.append({
                "language": test["language"],
                "question": test["prompt"],
                "expected": " | ".join(test["expected"]),
                "answer": "",
                "correct": False,
                "error": str(e)
            })

    if not results:
        print("No results to save.")
        return

    detail = pd.DataFrame(results)

    detail_file = os.path.join(
        OUTPUT_DIR, "language_test_details.csv"
    )
    detail.to_csv(detail_file, index=False, encoding="utf-8-sig")

    # Failed requests count as failures in this initial report.
    detail["correct"] = detail["correct"].fillna(False).astype(bool)

    summary = detail.groupby("language").agg(
        total_questions=("question", "count"),
        correct_answers=("correct", "sum"),
        average_total_seconds=("total_seconds", "mean"),
        average_generation_seconds=("generation_seconds", "mean"),
        average_tokens_per_second=("tokens_per_second", "mean")
    ).reset_index()

    summary["incorrect_answers"] = (
        summary["total_questions"] - summary["correct_answers"]
    )
    summary["accuracy_percent"] = (
        100 * summary["correct_answers"] /
        summary["total_questions"]
    ).round(2)

    summary_file = os.path.join(
        OUTPUT_DIR, "language_summary.csv"
    )
    summary.to_csv(summary_file, index=False, encoding="utf-8-sig")

    print("\n========== LANGUAGE SUMMARY ==========")
    print(summary.to_string(index=False))
    print("\nSaved reports:")
    print(detail_file)
    print(summary_file)

    print("\nFastest language by measured total response time:")
    valid = summary.dropna(subset=["average_total_seconds"])
    if not valid.empty:
        fastest = valid.loc[
            valid["average_total_seconds"].idxmin()
        ]
        print(
            fastest["language"],
            "-", fastest["average_total_seconds"], "seconds"
        )

    print("\nHighest measured keyword accuracy:")
    best = summary.sort_values(
        ["accuracy_percent", "average_total_seconds"],
        ascending=[False, True]
    ).iloc[0]
    print(
        best["language"],
        "-", best["accuracy_percent"], "%"
    )

if __name__ == "__main__":
    main()
