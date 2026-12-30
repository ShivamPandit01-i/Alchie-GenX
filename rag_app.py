
import os
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_groq import ChatGroq

# Load API key
env_path = Path(__file__).with_name(".env")
load_dotenv(env_path, override=True)

api_key = os.getenv("GROQ_API_KEY")

if not api_key or not api_key.strip():
    raise ValueError("GROQ_API_KEY missing in .env")

# Load embedding model
print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Knowledge base
documents = [
    "Python is a popular programming language.",
    "Machine learning allows computers to learn from data.",
    "Deep learning uses neural networks.",
    "Artificial intelligence enables machines to perform intelligent tasks.",
    "Java is an object-oriented programming language.",
    "Natural Language Processing helps computers understand human language.",
    "Neural networks are inspired by the human brain."
]

# Generate document embeddings once
doc_embeddings = embedding_model.encode(documents)

# Connect Groq LLM
llm = ChatGroq(
    api_key=api_key.strip(),
    model="openai/gpt-oss-120b",
    temperature=0.3
)

print("\n===== INTERACTIVE RAG CHATBOT =====")
print("Ask questions about the knowledge base.")
print("Type 'exit' to close.\n")

while True:

    query = input("You: ").strip()

    if query.lower() == "exit":
        print("Chatbot closed. Goodbye!")
        break

    if not query:
        print("Please enter a question.\n")
        continue

    # Generate query embedding
    query_embedding = embedding_model.encode([query])

    # Calculate similarity
    scores = cosine_similarity(
        query_embedding,
        doc_embeddings
    )[0]

    # Retrieve top 3 documents
    top_indices = scores.argsort()[::-1][:3]

    context = "\n".join(
        documents[i] for i in top_indices
    )

    # Generate response
    prompt = f"""
    Answer the question using only the given context.

    Context:
    {context}

    Question:
    {query}

    If the answer is unavailable in the context,
    say you do not have enough information.
    """

    try:
        response = llm.invoke(prompt)

        print("\n===== RETRIEVED DOCUMENTS =====")

        for rank, index in enumerate(top_indices, start=1):
            print(f"{rank}. {documents[index]}")
            print(f"   Similarity: {scores[index]:.4f}")

        print("\n===== AI ANSWER =====")
        print(response.content)
        print("\n" + "-" * 55 + "\n")

    except Exception as e:
        print("Error:", e, "\n")
