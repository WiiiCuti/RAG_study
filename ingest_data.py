import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DATA_PATH = "data/"
CHROMA_PATH = "chroma_db/"
def load_documents():
    loader = DirectoryLoader(DATA_PATH, glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load() 
    return documents  
def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index = True)
    chunks  = text_splitter.split_documents(documents)
    print(f"Đã chia tài {len(documents)} liệu thành {len(chunks)} đoạn văn.")
    return chunks
split_documents(load_documents())
def main():
    # Bước 1: Tải tài liệu [cite: 75]
    documents = load_documents()
    # Bước 2: Chia nhỏ [cite: 76]
    chunks = split_documents(documents)
    
    # Bước 3: Khởi tạo mô hình nhúng (Embeddings) chạy local trên RTX 3060 [cite: 77, 78]
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    # Bước 4: Tạo Vector Store và lưu trữ vào ổ cứng (Persistent Mode) [cite: 79, 81]
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH # Dữ liệu sẽ lưu vào thư mục chroma_db/ 
    )
    print(f"Đã hoàn tất lập chỉ mục và lưu vào {CHROMA_PATH}")

if __name__ == "__main__":
    main()