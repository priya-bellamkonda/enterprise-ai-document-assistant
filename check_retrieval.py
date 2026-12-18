from src.retriever import get_relevant_chunks

username = input("Your app username: ")
question = "What settings were used for TabNet?"

chunks = get_relevant_chunks(question, username, k=10)
for i, chunk in enumerate(chunks, 1):
    text = chunk.page_content.replace("\n", " ")
    flag = "  <-- HAS THE SETTINGS" if "1024" in text else ""
    print(f"{i}. {text[:120]}{flag}")