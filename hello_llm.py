import json
import os
import time

from openai import OpenAI
from pydantic import BaseModel, Field

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-6"

# List prices in USD per 1M tokens, December 2026: (input, output)
PRICES = {
    HAIKU: (0.10, 0.50),
    SONNET: (2.00, 10.00),
}

client = OpenAI(
    base_url="https://api.anthropic.com/v1/",
    api_key=os.environ["ANTHROPIC_API_KEY"],
)


def ask(model, messages, max_tokens=200):
    """Send one request, then print the reply, the token usage and the wait time."""
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=messages,
    )
    seconds = time.perf_counter() - start

    print(response.choices[0].message.content)
    print(f"[{model}] {seconds:.1f}s, finish_reason={response.choices[0].finish_reason}")
    print(response.usage)
    return response


# --- Exercise 1: hello ---
print("=== 1: Hello ===")
hello = {"role": "user", "content": "Say hello in one sentence."}
ask(HAIKU, [hello])

# --- Exercise 1b, step 1: the same question with a system prompt ---
print("\n=== 1b.1: System prompt ===")
pirate = {"role": "system", "content": "You are a pirate. Answer in one sentence."}
ask(HAIKU, [pirate, hello])

# --- Exercise 1b, step 2: a harder question on two models ---
# Correct answer: 07:50
HARD_QUESTION = """A SafeStore manager approves a blocked app for 3 hours, starting at 22:30.
The timer pauses while the phone is offline, and the phone is offline from 23:15 to 00:05.
The timer also pauses during the night block, from 00:30 to 06:00.
At what time does the approval expire? Explain briefly."""

print("\n=== 1b.2: Two models ===")
usages = {}
for model in (HAIKU, SONNET):
    response = ask(model, [{"role": "user", "content": HARD_QUESTION}], max_tokens=4000)
    usages[model] = response.usage
    print()

# --- Exercise 1b, step 3: structured output, two ways ---
APP_QUESTION = {"role": "user", "content": "Is a calculator app suitable for young children?"}

# (a) Ask for JSON in the system prompt, and hope for the right shape
print("=== 1b.3a: Ask for JSON ===")
json_rules = {
    "role": "system",
    "content": "Reply with JSON only, with two fields: "
    "answer (string) and confidence (number from 0 to 1).",
}
raw = ask(HAIKU, [json_rules, APP_QUESTION], max_tokens=1000).choices[0].message.content
try:
    data = json.loads(raw)
    print("answer:", data["answer"])
    print("confidence:", data["confidence"])
except (json.JSONDecodeError, KeyError, TypeError) as error:
    print("Parsing failed:", repr(error))
    print("Raw reply:", repr(raw))


# (b) Give the API a schema, and get a typed object back
class Answer(BaseModel):
    answer: str
    confidence: float = Field(description="A number from 0 to 1")


print("\n=== 1b.3b: Enforce a schema ===")
response = client.chat.completions.parse(
    model=HAIKU,
    max_tokens=1000,
    messages=[APP_QUESTION],
    response_format=Answer,
)
parsed = response.choices[0].message.parsed
if parsed is None:
    print("No parsed answer, finish_reason:", response.choices[0].finish_reason)
else:
    print("answer:", parsed.answer)
    print("confidence:", parsed.confidence, type(parsed.confidence))
print(response.usage)

# --- Exercise 1b, step 4: the cost of the two calls from step 2 ---
print("\n=== 1b.4: Cost ===")
for model, usage in usages.items():
    input_price, output_price = PRICES[model]
    input_cost = usage.prompt_tokens * input_price / 1_000_000
    output_cost = usage.completion_tokens * output_price / 1_000_000
    cost = input_cost + output_cost
    print(f"{model}: {usage.prompt_tokens} in, {usage.completion_tokens} out")
    print(f"  input ${input_cost:.6f} + output ${output_cost:.6f} = ${cost:.6f} per call")
    print(f"  1,000 calls: ${cost * 1000:.2f}")
