from rag_agent import get_agent_executor
from dotenv import load_dotenv

load_dotenv()

def test():
    print("Initializing agent...")
    try:
        executor = get_agent_executor()
        query = "Hello, who are you and what tools do you have?"
        print(f"Query: {query}")
        response = executor.invoke({"input": query})
        print("-" * 20)
        print("Response:", response["output"])
        print("-" * 20)
    except Exception as e:
        print(f"Error: {e}")
        print("Ensure you have set GOOGLE_API_KEY and QDRANT details in .env")

if __name__ == "__main__":
    test()
