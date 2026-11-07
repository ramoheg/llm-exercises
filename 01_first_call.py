from anthropic import Anthropic
from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    client = Anthropic()

    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=1000,
        messages=[{"role": "user", "content": "Hi there! Please tell me a funny joke"}],
    )

    block = response.content[0]

    print(f"Usage: {response.usage}")
    if block.type == "text":
        print(block.text)


if __name__ == "__main__":
    main()
