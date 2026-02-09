import os
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.prompts import ChatPromptTemplate
from langchain.memory import ConversationBufferWindowMemory
from langchain.tools.retriever import create_retriever_tool
from dotenv import load_dotenv

load_dotenv()

# Configuration
COLLECTION_NAME = "ai_agent"
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

def get_agent_executor():
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing")

    # Embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=GOOGLE_API_KEY)

    # Vector Store
    vectorstore = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY
    )

    # Retriever
    retriever = vectorstore.as_retriever()
    
    # Tool
    tool = create_retriever_tool(
        retriever,
        "vector",
        "Respond to all the questions related to the ones that come to you" 
    )
    tools = [tool]

    # LLM
    llm = ChatGoogleGenerativeAI(
        model="models/gemini-flash-latest", 
        google_api_key=GOOGLE_API_KEY,
        max_retries=3
    )

    # Prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant and you have to always use the 'vector' database tool to answer any question."),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])

    # Memory
    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        k=5, 
        return_messages=True
    )

    # Agent
    agent = create_tool_calling_agent(llm, tools, prompt)
    
    agent_executor = AgentExecutor(
        agent=agent, 
        tools=tools, 
        memory=memory, 
        verbose=True
    )

    return agent_executor
