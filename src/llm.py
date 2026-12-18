import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


def get_llm():
    """
    Returns a free open-weight chat model (served by Groq) that
    generates answers based on the context we give it.
    """
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0,  # 0 = focused, factual answers
    )
    return llm


# Test this file directly
if __name__ == "__main__":
    llm = get_llm()

    response = llm.invoke("Say hello and confirm you're working.")
    print(response.content)