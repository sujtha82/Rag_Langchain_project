#from langchain_groq import ChatGroq
from transformers import pipeline
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

def main():
    print(" Starting RAG System with Local Embeddings...")
    
    # Check if GROQ API key is set
    if not os.getenv("GROQ_API_KEY"):
        print(" GROQ_API_KEY not found in .env file")
        return
    
    # Initialize embedding model
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    print(" Local embeddings initialized")
    
    # Load the vectorstore
    try:
        db = Chroma(persist_directory="./chroma", embedding_function=embeddings)
        print(" ChromaDB loaded successfully")
    except Exception as e:
        print(f" Error loading ChromaDB: {str(e)}")
        return

    # Initialize chat model with a currently supported model
    # model = "mixtral-8x7b"
    chat = pipeline("text-generation", model="gpt2")  # Fully local, no API key
    print(" Chat model initialized")
    
    # Main interaction loop
    while True:
        query = input("\n Enter your question (or quit to exit): ")
        
        if query.lower() in ["quit", "exit"]:
            print(" Goodbye!")
            break
        
        try:
            # Search for relevant documents
            docs = db.similarity_search(query, k=3)
            context = "\n".join([doc.page_content for doc in docs])
            
            # Create the prompt
            prompt = f"""Based on the following context, please answer the question. 
            If you cannot answer based on the context alone, say so.

            Context:
            {context}

            Question: {query}
            """
            
            # Get response
            response = chat(prompt, max_new_tokens=150)  # <-- HuggingFace pipeline call
            print("\n Answer:", response[0]['generated_text'])

            #response = chat.invoke(prompt)
            #print("\n Answer:", response.content)

        except Exception as e:
            print(f" Error: {str(e)}")

if __name__ == "__main__":
    main()
