
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# ---------------------------------
# STEP 1: Load Environment Variables
# ---------------------------------

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY not found! Please check your .env file."
    )


# ---------------------------------
# STEP 2: Initialize Groq LLM
# ---------------------------------

llm = ChatGroq(
    api_key=api_key,
    model="openai/gpt-oss-120b",
    temperature=0.7,
    max_tokens=1024
)


# ---------------------------------
# STEP 3: Take User Input
# ---------------------------------

print("\n===================================")
print("       GENERATIVE AI CHATBOT")
print("===================================")

prompt = input("\nEnter what you want to ask: ")


# ---------------------------------
# STEP 4: Generate AI Response
# ---------------------------------

try:
    response = llm.invoke(prompt)

    # ---------------------------------
    # STEP 5: Display AI Response
    # ---------------------------------

    print("\n========== AI RESPONSE ==========\n")
    print(response.content)
    print("\n================================")

except Exception as e:
    print("\nSomething went wrong!")
    print("Error:", e)
