import re

import wikipedia  # pyright: ignore[reportMissingTypeStubs]
from anthropic import Anthropic
from anthropic.types import (
    Message,
    MessageParam,
    ToolParam,
    ToolResultBlockParam,
    ToolUseBlock,
)
from dotenv import load_dotenv
from pydantic import BaseModel

MODEL: str = "claude-haiku-5-5"

MAX_TOOL_ROUNDS: int = 5

ANSWER_PATTERN: str = r"<answer>(.*?)</answer>"

ARTICLE_SEARCH_TOOL: ToolParam = {
    "name": "get_article",
    "description": (
        "Retrieves the current content of a Wikipedia article. Use it when "
        "answering the question needs information that may be newer than your "
        "training data."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "search_term": {
                "type": "string",
                "description": (
                    "The search term to find the Wikipedia article, ideally the "
                    "article's title."
                ),
            },
        },
        "required": ["search_term"],
    },
}

SYSTEM_PROMPT: str = (
    "You will be asked a question by the user. If answering it requires "
    "information you were not trained on, use the get_article tool to get the "
    "content of a current Wikipedia article about the topic. If you can answer "
    "the question without more information, do so directly. Only call the tool "
    "when needed."
)


class ArticleSearchInput(BaseModel):
    search_term: str


def get_text(response: Message) -> str:
    return "".join(block.text for block in response.content if block.type == "text")


def extract_answer(text: str) -> str:
    match = re.search(ANSWER_PATTERN, text, re.DOTALL)

    if match is None:
        return text.strip()

    return match.group(1).strip()


def get_article(search_term: str) -> str:
    results: list[str] = wikipedia.search(search_term)  # pyright: ignore[reportUnknownVariableType]

    if not results:
        raise ValueError(f"No Wikipedia article found for '{search_term}'.")

    page = wikipedia.page(results[0], auto_suggest=False)  # pyright: ignore[reportUnknownMemberType]
    return str(page.content)  # pyright: ignore[reportUnknownMemberType]


def ask_claude(client: Anthropic, messages: list[MessageParam]) -> Message:
    return client.messages.create(
        model=MODEL,
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=messages,
        tools=[ARTICLE_SEARCH_TOOL],
    )


def run_article_tool(tool_use: ToolUseBlock) -> ToolResultBlockParam:
    try:
        inputs = ArticleSearchInput.model_validate(tool_use.input)
        print(f"Claude wants to get an article for '{inputs.search_term}'")
        return {
            "type": "tool_result",
            "tool_use_id": tool_use.id,
            "content": get_article(inputs.search_term),
        }
    except (ValueError, wikipedia.DisambiguationError, wikipedia.PageError) as e:
        return {
            "type": "tool_result",
            "tool_use_id": tool_use.id,
            "content": f"Error: {e}",
            "is_error": True,
        }


def answer_question(client: Anthropic, question: str) -> str:
    messages: list[MessageParam] = [
        {
            "role": "user",
            "content": (
                f"Answer the following question: <question>{question}</question>\n\n"
                "Keep your answer as short as possible and enclose it in "
                "<answer> tags."
            ),
        },
    ]

    response = ask_claude(client, messages)

    for _ in range(MAX_TOOL_ROUNDS):
        if response.stop_reason != "tool_use":
            return extract_answer(get_text(response))

        messages.append({"role": "assistant", "content": response.content})

        tool_results: list[ToolResultBlockParam] = [
            run_article_tool(block)
            for block in response.content
            if block.type == "tool_use"
        ]
        messages.append({"role": "user", "content": tool_results})

        response = ask_claude(client, messages)

    raise RuntimeError(f"Claude still wanted tools after {MAX_TOOL_ROUNDS} rounds.")


def main() -> None:
    load_dotenv()
    client: Anthropic = Anthropic()

    question: str = "Who won the most recent Formula 1 World Championship?"
    print(answer_question(client, question))


if __name__ == "__main__":
    main()
