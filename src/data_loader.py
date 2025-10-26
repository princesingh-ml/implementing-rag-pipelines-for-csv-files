from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

def load_csv(file_path: str):
    loader = CSVLoader(file_path)
    return loader.load()

def chunk_documents(documents, chunk_size=500, chunk_overlap=150):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size, chunk_overlap, separators=["\n\n", "\n", " ", ""]
    )
    return text_splitter.split_documents(documents)

if __name__ == "__main__":
    file_path = "../data/xrates_USD_2025-01-01_to_2025-01-30.csv"
    documents = load_csv(file_path)
    chunks = chunk_documents(documents)

    for i, chunk in enumerate(chunks):
        print(f"Chunk {i+1}:\n{chunk.page_content}\n")