from langchain_community.chat_models import ChatOllama

llm = ChatOllama(model="gemma3:1b", temperature=0.2)
print(llm.invoke("how to chain calls with multiple data source and LangChain?").content)
