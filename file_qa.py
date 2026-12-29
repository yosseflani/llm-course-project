"""Answer a question using only the text of one file.

Usage: python file_qa.py <file> ["question"]
"""

import os
import sys

from openai import OpenAI
from pydantic import BaseModel, Field

MODEL = "claude-haiku-5-5"
NOT_FOUND = "I can't find that in the document."

SYSTEM_PROMPT = f"""You answer questions about a document.

Rules:
- Answer only from the document. Do not use outside knowledge and do not guess.
- Copy into "quote" the exact passage that supports the answer, word for word.
- If the answer is not in the document, set "found" to false, leave "quote" empty,
  and set "answer" to exactly: {NOT_FOUND}
- Otherwise, answer in the language of the question."""


class FileAnswer(BaseModel):
    answer: str
    quote: str = Field(description="Exact passage from the document, or empty if not found")
    found: bool


def normalize(text):
    """Turn every run of spaces and line breaks into a single space."""
    return " ".join(text.split())


def quote_is_valid(quote, document):
    """Check that the quote is not empty and really appears in the document."""
    quote = normalize(quote)
    return bool(quote) and quote in normalize(document)


def ask_document(client, document, question):
    user_message = (
        f"--- DOCUMENT START ---\n{document}\n--- DOCUMENT END ---\n\n"
        f"Question: {question}"
    )
    return client.chat.completions.parse(
        model=MODEL,
        max_tokens=2000,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        response_format=FileAnswer,
    )


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        sys.exit('Usage: python file_qa.py <file> ["question"]')

    with open(sys.argv[1], encoding="utf-8") as file:
        document = file.read()
    question = sys.argv[2] if len(sys.argv) > 2 else input("Question: ")

    client = OpenAI(
        base_url="https://api.anthropic.com/v1/",
        api_key=os.environ["ANTHROPIC_API_KEY"],
    )
    response = ask_document(client, document, question)
    result = response.choices[0].message.parsed
    if result is None:
        sys.exit(f"No answer, finish_reason: {response.choices[0].finish_reason}")

    print("Answer:", result.answer)
    print("Quote: ", result.quote)
    print("Found: ", result.found)
    if result.found:
        if quote_is_valid(result.quote, document):
            print("Quote check: OK")
        else:
            print("WARNING: the quote does not appear in the document!")
    print(response.usage)


if __name__ == "__main__":
    main()
