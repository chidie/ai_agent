from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()

# Output schema
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# New Agent API
interview_agent = create_agent(
    model="openai:gpt-4o-mini",
    tools=[],      
    system_prompt=SystemMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "You are an interviewer. "
                    "Your job is to answer user questions and wrap the final "
                    "output inside this Pydantic format:\n\n"
                    f"{parser.get_format_instructions()}"
                )
            }
        ]
    ),
)

# Run the agent
result = interview_agent.invoke(
    {
        "messages": [
            HumanMessage("How many years of work experience qualifies for a senior AI engineer?")
        ]
    }
)


ai_content = result['messages'][-1].content  # last message is AIMessage
parsed = parser.parse(ai_content)
print(parsed.topic)
print(parsed.summary)
print(parsed.sources)
print(parsed.tools_used)
