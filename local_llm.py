"""Run a small open model on this computer.

Usage: python local_llm.py                          run the exercise
       python local_llm.py "prompt" [temperature]   try your own prompt three times
"""

import sys

from transformers import pipeline

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

generator = pipeline("text-generation", model=MODEL)


def ask(prompt, **options):
    """Send one chat message to the local model and return only its reply."""
    messages = [{"role": "user", "content": prompt}]
    result = generator(messages, **options)
    return result[0]["generated_text"][-1]["content"]


# --- Your own experiment, from the command line ---
if len(sys.argv) > 1:
    sys.stdout.reconfigure(encoding="utf-8")
    temperature = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    print(f"=== temperature={temperature} ===")
    for run in range(1, 4):
        reply = ask(sys.argv[1], max_new_tokens=40, do_sample=True, temperature=temperature)
        print(f"{run}. {reply}")
    sys.exit()

# --- Exercise 2: a prompt from the SafeStore theme ---
print("=== Local reply ===")
print(ask("In two sentences, why might a religious family want a phone with filtered apps?",
          max_new_tokens=100))

# --- Exercise 2: compare two temperatures ---
SLOGAN_PROMPT = "Write a short slogan for a filtered app store for religious families."

for temperature in (0.2, 1.5):
    print(f"\n=== temperature={temperature} ===")
    for run in range(1, 4):
        reply = ask(SLOGAN_PROMPT, max_new_tokens=40, do_sample=True, temperature=temperature)
        print(f"{run}. {reply}")
