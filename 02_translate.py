from anthropic import Anthropic
from dotenv import load_dotenv


def translate(client: Anthropic, word: str, language: str) -> str:
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=50,
        messages=[
            {
                "role": "user",
                "content": f"Translate '{word}' to {language}. Only respond with the translated word, nothing else.",
            }
        ],
    )

    block = response.content[0]

    if block.type != "text":
        raise ValueError("Expected a text response from the model.")

    return block.text.strip()


def main() -> None:
    load_dotenv()
    client = Anthropic()

    print(translate(client, "hello", "Spanish"))
    print(translate(client, "chicken", "Italian"))
    print(translate(client, "apple", "French"))


if __name__ == "__main__":
    main()
