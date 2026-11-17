from anthropic import Anthropic
from anthropic.types import Message, ToolParam
from dotenv import load_dotenv
from pydantic import BaseModel
from wikipedia_tools import generate_wikipedia_reading_list

RESEARCH_TOOL: ToolParam = {
    "name": "generate_wikipedia_reading_list",
    "description": (
        "Saves a reading list of Wikipedia articles about a research topic to a "
        "Markdown file. Provide the titles of Wikipedia articles that are likely "
        "relevant. The tool looks up each title on Wikipedia, keeps only articles "
        "that actually exist, and saves their titles and links."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "research_topic": {
                "type": "string",
                "description": "The topic the user wants to research.",
            },
            "article_titles": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Titles of Wikipedia articles relevant to the topic, written "
                    "the way Wikipedia names its articles, for example "
                    "'Photosynthesis' or 'History of the Internet'."
                ),
            },
        },
        "required": ["research_topic", "article_titles"],
    },
}

SYSTEM_PROMPT: str = (
    "You are a research assistant who builds reading lists from Wikipedia. "
    "Choose a mix of broad overview articles and more specific ones, so the "
    "reader can start with the basics and then go deeper."
)


class ResearchInput(BaseModel):
    research_topic: str
    article_titles: list[str]


def get_text(response: Message) -> str:
    return "".join(block.text for block in response.content if block.type == "text")


def get_research_help(client: Anthropic, topic: str, num_articles: int) -> None:

    response: Message = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"I want to learn about {topic}. Find {num_articles} Wikipedia "
                "articles that would help me understand it, and save them to my"
                " reading list.",
            }
        ],
        tools=[RESEARCH_TOOL],
        tool_choice={"type": "tool", "name": "generate_wikipedia_reading_list"},
    )

    match response.stop_reason:
        case "tool_use":
            tool_use = next(
                block for block in response.content if block.type == "tool_use"
            )

            if tool_use.name == "generate_wikipedia_reading_list":
                print("Claude wants to use research tool")
                try:
                    inputs = ResearchInput.model_validate(tool_use.input)
                    saved = generate_wikipedia_reading_list(
                        inputs.research_topic, inputs.article_titles
                    )
                    print(
                        f"Saved {saved} of {len(inputs.article_titles)} articles "
                        f"for '{inputs.research_topic}'."
                    )
                except ValueError as e:
                    print(f"Error: {e}")

        case "end_turn":
            print("Claude did not want to use a tool. It responded with:")
            print(get_text(response))

        case _:
            print(f"Unexpected stop reason: {response.stop_reason}")


def main() -> None:
    load_dotenv()
    client: Anthropic = Anthropic()

    get_research_help(client, "Pirates Across The World", 7)
    get_research_help(client, "History of Hawaii", 3)
    get_research_help(client, "are animals conscious?", 3)


if __name__ == "__main__":
    main()
