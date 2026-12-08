import os
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_core.messages import AIMessage,HumanMessage
from langchain_qdrant import QdrantVectorStore,RetrievalMode,FastEmbedSparse
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder
# loading Document
load_dotenv()

embedding_model=OllamaEmbeddings(
    model="embeddinggemma-2:740m"
)
sparse_model=FastEmbedSparse(model_name="Qdrant/bm25")

if os.path.exists("vector_store"):
    print("Vector store already available")
    vector_store=QdrantVectorStore(
        client=QdrantClient(path="QdrantStore"),
        embedding=embedding_model,
        sparse_embedding=sparse_model,
        collection_name="kaveri_hospital",
        retrieval_model=RetrievalMode.HYBRID
    )
else:
    
    loader=UnstructuredLoader(file_path="kaveri-hospital-handbook.pdf")
    docs=loader.load()
    pages={}
    for doc in docs:
        page=doc.metadata.get("page_number",0)
        pages[page]=pages.get(page,"") + doc.page_content +  "\n"
    docs=[Document(page_content=page_content,metadata={"page_number":page_number}) for page_number,page_content in pages.items()]    

    # splitting Document
    # docs="\n".join(doc.page_content for doc in docs)

    # chunking
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks=splitter.split_documents(docs)
    
    #vector embedding
    # embedding_model=OllamaEmbeddings(
    #     model="embeddinggemma-2:740m"
    # )

    #vector store
    vector_store=QdrantVectorStore.from_documents(
        path="QdrantStore",
        embedding=embedding_model,
        sparse_embedding=sparse_model,
        collection_name="kaveri_hospital",
        documents=chunks,
        retrieval_model=RetrievalMode.HYBRID
    )
    

rewrite_prompt=ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's question so it makes sense without the chat history."
                "Replace words like he,she,it and that with what they refer to."
                "Do Not answer it. return only the question."),
    MessagesPlaceholder("chat_history"),
    ("human","{question}"),
])

answer_prompt=ChatPromptTemplate.from_messages([
    ("system","you are a helpful assistant for Kaveri Hospital.\n"
     "Answer the question using only the context below."
     "If the answer is not in the context, say \"I don't know based on the document.\"\n"
     "After every fact, cite the page i tcame from, like this:[page 3]\n\n"
     "context:\n{context}"),
     MessagesPlaceholder("chat_history"),
     ("human","{question}")
    
])

parser=StrOutputParser()

aws_bedrock_api_key=os.getenv("aws_api_key")
llm=ChatOpenAI(
    model="moonshotai.kimi-k2.5",
    base_url="https://bedrock-mantle.ap-southeast-2.api.aws/v1",
    api_key=aws_bedrock_api_key
)
reranker=CrossEncoder("cross-encoder/ms-macro-MiniLM-L-6-v2")
def rerank(question,docs,top_n=4):
    scores=reranker.predict([(question,doc.page_content) for doc in docs])
    ranked=sorted(zip(docs,scores),key=lambda pair:pair[1],reverse=True)
    return [doc for doc,score in ranked[:top_n]]

rewrite_chain=rewrite_prompt| llm | parser
answer_chain=answer_prompt| llm | parser
chat_history=[]
while True:
    query=input("You: ")
    if chat_history:
        search_query=rewrite_chain.invoke({"chat_history":chat_history,"question": query})
    else:
        search_query=query
        
    candidates=vector_store.similarity_search(query=search_query,k=25)
    relevant_docs=rerank(question=search_query,docs=candidates)
    context=""
    
    for doc in relevant_docs:
        page_number=doc.metadata.get("page_number",0)
        context += f"[page {page_number}] \n {doc.page_content} \n\n"
    print(context)
    response=""
    for chunk in answer_chain.stream({"context":context,"chat_history":chat_history,"question":search_query}):
        print(chunk, end="",flush=True)
        response+=chunk
    chat_history.append(HumanMessage(query))
    chat_history.append(AIMessage(response))
    print(f"Assistant: {response}\n")