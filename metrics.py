import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.translate.bleu_score import sentence_bleu

# load once
_embedder = SentenceTransformer("all-MiniLM-L6-v2")


# -----------------------------
# Variability metrics
# -----------------------------

def unique_response_ratio(outputs):
    return len(set(outputs)) / len(outputs) if outputs else 0


def lexical_diversity(outputs):
    tokens = []
    for o in outputs:
        tokens.extend(o.lower().split())
    return len(set(tokens)) / len(tokens) if tokens else 0


def output_length_stats(outputs):
    lengths = [len(o.split()) for o in outputs]
    if not lengths:
        return 0, 0
    return float(np.mean(lengths)), float(np.var(lengths))


def self_bleu(outputs):
    scores = []
    for i in range(len(outputs)):
        refs = [o.split() for j, o in enumerate(outputs) if j != i]
        hyp = outputs[i].split()
        if refs:
            scores.append(sentence_bleu(refs, hyp))
    return float(np.mean(scores)) if scores else 0


# -----------------------------
# Semantic metrics
# -----------------------------

def semantic_similarity(outputs):
    if len(outputs) < 2:
        return 0
    embeddings = _embedder.encode(outputs)
    sim = cosine_similarity(embeddings)
    return float(np.mean(sim[np.triu_indices(len(outputs), k=1)]))


def embedding_variance(outputs):
    if len(outputs) < 2:
        return 0
    embeddings = _embedder.encode(outputs)
    return float(np.mean(np.var(embeddings, axis=0)))


def prompt_response_similarity(prompt, outputs):
    if not outputs:
        return 0
    p_emb = _embedder.encode([prompt])[0]
    o_emb = _embedder.encode(outputs)
    sims = cosine_similarity([p_emb], o_emb)[0]
    return float(np.mean(sims))
