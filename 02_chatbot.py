from anthropic import Anthropic
from anthropic.types import MessageParam
from dotenv import load_dotenv


def get_reply(client: Anthropic, messages: list[MessageParam]) -> str:
    with client.messages.stream(
        model="claude-haiku-5-5", max_tokens=1000, messages=messages
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)

        print()
        return stream.get_final_text()


def main() -> None:
    load_dotenv()
    client: Anthropic = Anthropic()
    messages: list[MessageParam] = []

    while True:
        user_input: str = input("You: ").strip()

        if user_input.lower() == "quit":
            break

        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        print("Claude: ", end="")
        reply: str = get_reply(client, messages)
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
