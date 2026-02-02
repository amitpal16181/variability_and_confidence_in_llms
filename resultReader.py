import pandas as pd
import json

with open("results/results.json", "r", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame(data)

# access fields
prompt = df.loc[3, "prompt"]
responses = df.loc[3, "llm_outputs"]
metrics = df.loc[3, "metrics"]

print("Prompt:", prompt)
print("Responses:", responses)
print("Metrics:", metrics)