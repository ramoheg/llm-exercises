from anthropic import Anthropic
from anthropic.types import Message, ToolParam
from dotenv import load_dotenv
from pydantic import BaseModel

TOOLS: list[ToolParam] = [
    {
        "name": "return_translations",
        "description": "Returns the translations of the text in all requested languages.",
        "input_schema": {
            "type": "object",
            "properties": {
                "english": {
                    "type": "string",
                    "description": "The text translated into English.",
                },
                "spanish": {
                    "type": "string",
                    "description": "The text translated into Spanish.",
                },
                "french": {
                    "type": "string",
                    "description": "The text translated into French.",
                },
                "japanese": {
                    "type": "string",
                    "description": "The text translated into Japanese.",
                },
                "arabic": {
                    "type": "string",
                    "description": "The text translated into Arabic.",
                },
            },
            "required": ["english", "spanish", "french", "japanese", "arabic"],
        },
    }
]


class Translations(BaseModel):
    english: str
    spanish: str
    french: str
    japanese: str
    arabic: str


def translate(client: Anthropic, text: str) -> Translations:
    response: Message = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=500,
        messages=[
            {
                "role": "user",
                "content": (
                    f"<text>\n{text}\n</text>\n\n"
                    "Translate this text into English, Spanish, French, Japanese"
                    " and Arabic."
                ),
            }
        ],
        tools=TOOLS,
        tool_choice={"type": "tool", "name": "return_translations"},
    )

    tool_use = next(
        (block for block in response.content if block.type == "tool_use"), None
    )

    if tool_use is None:
        raise ValueError("Claude did not return the translation.")

    return Translations.model_validate(tool_use.input)


def main():
    load_dotenv()
    client: Anthropic = Anthropic()

    translations = translate(client, "How much does this cost?")

    print(f"English:  {translations.english}")
    print(f"Spanish:  {translations.spanish}")
    print(f"French:   {translations.french}")
    print(f"Japanese: {translations.japanese}")
    print(f"Arabic:   {translations.arabic}")


if __name__ == "__main__":
    main()
