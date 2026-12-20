"""
Example usage of dataset loading and prompt formatting for Meta-Llama-3-8B-Instruct.

Demonstrates formatting conversation samples into Llama-3 chat template format.
"""
from src.prompt_formatter import format_chat_prompt


def main() -> None:
    sample_conversations = [
        [
            {"role": "system", "content": "You are a helpful and concise AI assistant."},
            {"role": "user", "content": "How do I reverse a list in Python?"},
            {
                "role": "assistant",
                "content": "You can reverse a list using slicing `lst[::-1]` or the `.reverse()` method.",
            },
        ],
        [
            {"role": "system", "content": "You are a technical writing assistant."},
            {"role": "user", "content": "Explain what docstrings are in Python."},
            {
                "role": "assistant",
                "content": "Docstrings are string literals placed right after function, class, or module definitions to document purpose.",
            },
        ],
    ]

    print("--- Formatted Llama-3 Prompts ---")
    for idx, conv in enumerate(sample_conversations, 1):
        formatted = format_chat_prompt(conv, model_family="llama3")
        print(f"\nSample {idx}:")
        print(formatted)


if __name__ == "__main__":
    main()
