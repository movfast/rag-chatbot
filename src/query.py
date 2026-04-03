"""Query the RAG pipeline: retrieve relevant chunks and generate a response."""
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.prompts import ChatPromptTemplate
from src.config import EMBEDDING_MODEL, LLM_MODEL, TOP_K, INDEX_PATH

PROMPT_TEMPLATE = """Answer based on the following context. Cite which parts you used.

Context:
{context}

Question: {question}

Answer:"""

def query(question, index_path=INDEX_PATH):
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    documents = vectorstore.similarity_search_with_score(question, k=TOP_K)
    print(f"\nRetrieved {len(documents)} chunks:")
    for i, (doc, score) in enumerate(documents):
        print(f"  [{i+1}] score={score:.3f} — {doc.page_content[:80]}...")
    context = "\n\n---\n\n".join([doc.page_content for doc, _ in documents])
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    chain = prompt | ChatOpenAI(model=LLM_MODEL, temperature=0)
    return chain.invoke({"context": context, "question": question}).content
