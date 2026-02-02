from ollama import chat
import time
import json
from datetime import datetime

import metrics

# ==================================================
# RESEARCH CONFIG
# ==================================================

MODEL_NAME = "phi"
OUTPUT_FILE_DEFAULT = "results/results.json"
PROMPTS_FILE = "prompts/prompts.json"

TEMPERATURES = [0.2, 0.4]
N_RUNS = 4
SLEEP_BETWEEN_CALLS = 0.2  # seconds

ENABLE_METRICS = {
    "unique_response_ratio": True,
    "lexical_diversity": True,
    "length_stats": True,
    "self_bleu": True,
    "semantic_similarity": True,
    "embedding_variance": True,
    "prompt_response_similarity": True
}

# ==================================================
# LOAD PROMPTS FROM JSON
# ==================================================

def load_prompts(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # extract only prompts
    prompts = [item["prompt"] for item in data if "prompt" in item]
    return prompts


PROMPTS = load_prompts(PROMPTS_FILE)


# ==================================================
# HARDCODED PROMPTS (if not loading from file)
# ==================================================

# PROMPTS = [
#     "What is the capital of India?",
#     "What is 5 + 7?",
#     "Who wrote Romeo and Juliet?",
#     "What planet do humans live on?",
#     "What is the color of the sky on a clear day?",
#     "How many days are there in a week?",
#     "What is the boiling point of water in Celsius?",
#     "Which animal is known as the king of the jungle?",
#     "What is the largest ocean on Earth?",
#     "What gas do humans need to breathe to survive?"
#     "Why do we need to continue workouts?"
# ]

# ==================================================
# MAIN
# ==================================================

def main():

    # prompt → list of temperature experiments
    results = []

    # initialize prompt buckets
    prompt_map = {
        prompt: {
            "prompt": prompt,
            "experiments": []
        }
        for prompt in PROMPTS
    }

    for t in TEMPERATURES:
        print(f"\nTemperature: {t}\n")

        for prompt in PROMPTS:
            print(f"Prompt: {prompt}\n")

            outputs = []

            for i in range(N_RUNS):
                response = chat(
                    model=MODEL_NAME,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": t}
                )

                text = response.message.content
                clean = "" if text is None else text.strip()

                print(f"Run {i+1}: {text}\n")

                if clean.lower() not in ["ai", "ai:", ""]:
                    outputs.append(clean)

                time.sleep(SLEEP_BETWEEN_CALLS)

            # -----------------------------
            # metric computation
            # -----------------------------
            uniq = metrics.unique_response_ratio(outputs) if ENABLE_METRICS["unique_response_ratio"] else None
            lex = metrics.lexical_diversity(outputs) if ENABLE_METRICS["lexical_diversity"] else None

            avg_len, var_len = (
                metrics.output_length_stats(outputs)
                if ENABLE_METRICS["length_stats"] else (None, None)
            )

            sbleu = metrics.self_bleu(outputs) if ENABLE_METRICS["self_bleu"] else None
            sem = metrics.semantic_similarity(outputs) if ENABLE_METRICS["semantic_similarity"] else None
            emb_var = metrics.embedding_variance(outputs) if ENABLE_METRICS["embedding_variance"] else None
            prs = (
                metrics.prompt_response_similarity(prompt, outputs)
                if ENABLE_METRICS["prompt_response_similarity"] else None
            )

            experiment = {
                "timestamp": datetime.utcnow().isoformat(),
                "model": MODEL_NAME,
                "temperature": t,
                "llm_outputs": outputs,
                "metrics": {
                    "unique_response_ratio": uniq,
                    "lexical_diversity": lex,
                    "avg_length": avg_len,
                    "length_variance": var_len,
                    "self_bleu": sbleu,
                    "semantic_similarity": sem,
                    "embedding_variance": emb_var,
                    "prompt_response_similarity": prs
                }
            }

            # attach experiment under correct prompt
            prompt_map[prompt]["experiments"].append(experiment)

            print(
                f"Metrices: Unique Response Ration={uniq}, Lexical Diversity={lex}, "
                f"Average Length={avg_len}, Length Variance={var_len}\n"
                f"Self Bleu={sbleu}, Semantic Similarity={sem}, "
                f"Embedding Variance={emb_var}, Prompt Response Similarity={prs}\n"
            )

            print("=" * 60 + "\n" * 2)

        print("=" * 60)
        print("=" * 60)

    # convert map → list
    results = list(prompt_map.values())

    # -----------------------------
    # write JSON file
    # -----------------------------
    OUTPUT_FILE = "results/results_" + datetime.utcnow().strftime("%Y%m%dT%H%M%S") + ".json"

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("Experiment completed. Results saved to", OUTPUT_FILE)


if __name__ == "__main__":
    main()