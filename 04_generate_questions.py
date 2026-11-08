from anthropic import Anthropic
from dotenv import load_dotenv


def generate_questions(client: Anthropic, topic: str, num_questions: int) -> str:
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=500,
        system=f"You are an expert on {topic}. Generate thought-provoking questions as a numbered list.",
        messages=[
            {
                "role": "user",
                "content": f"Generate {num_questions} questions about {topic}.",
            }
        ],
        stop_sequences=[f"\n{num_questions + 1}."],
    )

    print(response.stop_reason)

    return "".join(
        block.text for block in response.content if block.type == "text"
    ).strip()


def main() -> None:
    load_dotenv()
    client: Anthropic = Anthropic()

    print(generate_questions(client, topic="free will", num_questions=3))


if __name__ == "__main__":
    main()
