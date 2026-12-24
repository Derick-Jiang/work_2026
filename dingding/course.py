
import os
from pathlib import Path

from urllib.parse import urlsplit

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from openai import APIError

load_dotenv(r"C:\Users\guaizi\Desktop\.env")



def course_model() -> ChatOpenAI:
    model = os.getenv("MODEL_NAME")
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("BASE_URL")


    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url or "https://api.openai.com/v1",
        use_responses_api=False,
        timeout=60,
        max_retries=1,
    )

