from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

# 1) Load & split
loader = PyPDFLoader("test.pdf")
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
chunks = splitter.split_documents(docs)

# 2) Local embeddings via Ollama
emb = OllamaEmbeddings(model="nomic-embed-text")  # ensure you've 'ollama pull nomic-embed-text'
vect = FAISS.from_documents(chunks, emb)
retriever = vect.as_retriever(search_kwargs={"k": 4})

# 3) Local LLM
llm = ChatOllama(model="gemma3:1b", temperature=0)

prompt = ChatPromptTemplate.from_template(
    """Answer using ONLY the context. If missing, say you don't know.

<context>
{context}
</context>

Question: {input}"""
)
doc_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, doc_chain)

question = "Give me a concise summary of the document."
resp = rag_chain.invoke({"input": question})
print("\nQ:", question)
print("\nA:", resp["answer"])
