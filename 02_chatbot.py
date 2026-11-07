from anthropic import Anthropic
from anthropic.types import MessageParam
from dotenv import load_dotenv


def get_reply(client: Anthropic, messages: list[MessageParam]) -> str:
    response = client.messages.create(
        model="claude-haiku-5-5", max_tokens=1000, messages=messages
    )

    return "".join(block.text for block in response.content if block.type == "text")


def main() -> None:
    load_dotenv()
    client: Anthropic = Anthropic()
    messages: list[MessageParam] = []

    while True:
        user_input: str = input("You: ")

        if user_input.strip().lower() == "quit":
            break

        if not user_input.strip():
            continue

        messages.append({"role": "user", "content": user_input})

        reply: str = get_reply(client, messages)
        messages.append({"role": "assistant", "content": reply})

        print(f"Claude: {reply}")


if __name__ == "__main__":
    main()
