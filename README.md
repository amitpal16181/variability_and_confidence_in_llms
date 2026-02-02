## Temperature in Large Language Models

Large Language Models (LLMs) generate text by predicting the **next token** based on a probability distribution over all possible tokens.

At each generation step, the model assigns probabilities such as:

- "New" → 0.72  
- "Delhi" → 0.20  
- "Mumbai" → 0.05  
- "AI" → 0.03  

The model must then **sample one token** from this distribution.

### What is Temperature?

**Temperature** is a hyperparameter that controls how random or deterministic this sampling process is.

- **Low temperature** → deterministic behavior  
- **High temperature** → exploratory and diverse behavior  

Temperature does **not change what the model knows**.  
It only changes **how probabilities are used during token selection**.

---

### Mathematical Formulation

Given an original probability distribution \( P_i \) over tokens, temperature rescales it as:

\[
P_i' =
\frac{e^{\log(P_i)/T}}
{\sum_j e^{\log(P_j)/T}}
\]

Where:

- \( P_i \) = original probability of token *i*  
- \( T \) = temperature  
- \( P_i' \) = adjusted probability after temperature scaling  

---

### Effect of Temperature

| Temperature | Behavior |
|------------|----------|
| **T → 0** | Almost deterministic, always selects highest-probability token |
| **0.2 – 0.4** | Very stable, factual responses |
| **0.5 – 0.7** | Moderate variation in wording |
| **0.8 – 1.0** | High diversity, unstable for small models |
| **> 1.0** | Chaotic sampling, hallucinations likely |

---

### Intuition

- **Low temperature** sharpens the probability distribution  
- **High temperature** flattens the distribution  

This means:

- Low temperature → model follows its strongest belief  
- High temperature → model explores weaker alternative beliefs  

---