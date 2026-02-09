import sys
print("Python executable:", sys.executable)
try:
    import langchain
    print("LangChain version:", langchain.__version__)
    import langchain.agents
    print("langchain.agents dir:", dir(langchain.agents))
except ImportError as e:
    print("ImportError:", e)
except Exception as e:
    print("Error:", e)
