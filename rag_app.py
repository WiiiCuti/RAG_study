from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

CHROMA_PATH = "chroma_db/"

# 1. Định hình vai trò của AI qua Prompt Template [cite: 117]
template = """Bạn là một trợ lý AI chuyên nghiệp cho tài liệu kỹ thuật. Sử dụng tiếng việt để trả lời các câu hỏi dựa trên

Ngữ cảnh: {context}
đây là bản tóm tắt đoạn hội thoại trước đó: {history}
Câu hỏi: {question}
Trả lời chi tiết:""" 

def main():
    # 2. Chuẩn bị Embeddings (Phải trùng loại với file ingest_data.py)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    # 3. Tải Vector Store đã lưu
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    
    # 4. Khởi tạo Retriever (Lấy ra 3 đoạn văn liên quan nhất)
    retriever = db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4}) 
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # 5. Khởi tạo Llama 3 chạy local qua Ollama
    llm = ChatOllama(model="llama3", temperature=0.1) 

    # 6. Xây dựng RAG Chain bằng LCEL (LangChain Expression Language) [cite: 130, 137]
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs) 

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()} # chính là cái dictionary, dùng để truyền vào cái 
        | prompt 
        | llm 
        | StrOutputParser() 
    ) 
    template_history_chat = """Hãy tóm tắt đoạn hội thoại dưới đây thành một câu duy nhất 
        nhưng vẫn giữ được các thực thể quan trọng (tên công nghệ, lỗi, hoặc yêu cầu chính).
        Hội thoại:
        {history}
        Bản tóm tắt ngắn gọn:"""
    prompt_history = ChatPromptTemplate.from_template(template_history_chat)
    def sumary_history_chat(history):
        # history = embeddings.aembed_query(history)
        response = llm.invoke(prompt_history.format(history=history))
        return response.content
    list_history = []
    def rag_chain_with_source(question):
        # 1. Truy xuất tài liệu gốc kèm Metadata [cite: 188]
        docs = retriever.invoke(question)
        # print(docs)
        # 2. Chuẩn bị ngữ cảnh cho Prompt
        context = "\n\n".join(doc.page_content for doc in docs)
        # 3. Lấy danh sách nguồn duy nhất (tên file) [cite: 190, 191]
        sources = set(f"{doc.metadata.get('source', 'N/A')} + Trang:{doc.metadata.get('page','N/A')}" for doc in docs)
        
        # 4. Gọi LLM sinh câu trả lời [cite: 193]
        response = llm.invoke(prompt.format(context=context, question=question, history = sumary_history_chat(list_history[-10:])))
        # print(response)
        list_history.append(f"Q: {question}\nA: {response.content}")
        return {
            "answer": response.content,
            "sources": list(sources)
        }
        

    # 7. Vòng lặp chat
    print("--- Trợ lý AI đã sẵn sàng! (Gõ 'exit' để thoát) ---")
    while True:
        question = input("\nBạn hỏi: ")
        if question.lower() == 'exit': break
        
        result = rag_chain_with_source(question)
        print(f"AI Assistant: {result['answer']}")
        print(f"Nguồn tham khảo: {', '.join(result['sources'])}")

if __name__ == "__main__":
    main() 