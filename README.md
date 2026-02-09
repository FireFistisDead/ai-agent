# Voice RAG Chatbot (LangChain Port)

This project is a Python-based implementation of the "Voice RAG Chatbot with ElevenLabs and Gemini" n8n workflow. It uses LangChain, Google Gemini, Qdrant, and FastAPI.

## Prerequisites

- Python 3.9+
- API Keys for:
    - Google Gemini (`AIzaSyAmfbjY55krfYc5s0sJtPgreebKGAj9EbI`)
    - Qdrant (`QDRANT_URL`, `QDRANT_API_KEY`)
    - ElevenLabs (for the widget/voice part)

## Installation

1.  Navigate to the project directory:
    ```bash
    cd voice-rag-bot
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3.  Configure Environment:
    - Copy `.env.example` to `.env`:
        ```bash
        copy .env.example .env
        ```
    - Edit `.env` and add your actual API keys.

## Usage

### 1. Ingest Documents
Place your `.txt` or `.pdf` files in the `data/` directory (create it if it doesn't exist).
Then run the ingestion script:

```bash
python ingest.py
```

This will load documents, split them, and index them into your Qdrant collection (`ai_agent`).

### 2. Run the Server
Start the FastAPI server which listens for ElevenLabs webhooks:

```bash
python server.py
```

The server will run on `http://0.0.0.0:8000`.
The webhook endpoint is `POST http://localhost:8000/webhook`.

### 3. Test Manually
You can test the agent logic without the server:

```bash
python test_manual.py
```

## Integration with ElevenLabs

In your ElevenLabs Agent configuration (or whatever client you are using):
1.  Set the **Tool / Webhook** URL to your server's public URL (use ngrok if running locally).
    - URL: `https://your-domain.com/webhook`
2.  Ensure the request body format sends the user input as `question`:
    ```json
    {
      "question": "User's voice input converted to text"
    }
    ```
