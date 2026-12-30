
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load API key from project .env file
env_path = Path(__file__).with_name(".env")
load_dotenv(dotenv_path=env_path, override=True)

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

# Initialize Groq LLM
llm = ChatGroq(
    api_key=api_key.strip(),
    model="openai/gpt-oss-120b",
    temperature=0.7,
    max_tokens=None
)

# Create structured prompt
structured_prompt = PromptTemplate(
    input_variables=["topic"],
    template="""
    Provide a brief explanation of {topic}
    and list its three main concepts.
    Use simple and understandable language.
    """
)

# Create output parser
parser = StrOutputParser()

# Create LangChain pipeline
chain = structured_prompt | llm | parser

# Take user input
topic = input("Enter the topic: ")

inputs = {"topic": topic}

# Generate response
try:
    response = chain.invoke(inputs)

    print("\n===== PROMPT CHAINING RESULT =====")
    print(response)

except Exception as e:
    print("\nError occurred:", e)
