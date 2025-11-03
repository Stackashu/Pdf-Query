from langchain_google_genai import ChatGoogleGenerativeAI 
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter # for splitting the texts
from langchain_community.vectorstores import FAISS  # # this is like vectrorDb
# from langchain.messages import 
from  pypdf import PdfReader
from dotenv import load_dotenv
load_dotenv()
import os

api_key = os.getenv("GOOGLE_API_KEY")


pdfreader = PdfReader('pdfff.pdf')

from typing_extensions import Concatenate ## this is for reading the pdf which we are importing in above line

raw_text = ' '
for i , page in enumerate(pdfreader.pages):
    content = page.extract_text()   ## here we are just extracting the text from the pages of the pdf and then adding to thr raw_text
    if content:
        raw_text +=content


text_splitter = CharacterTextSplitter(
    separator = "\n", #entire text will be splitted based on this
    chunk_size = 800,   ## lenght of one sentence 
    chunk_overlap = 200, ## how much words should overlap of previous line 
    length_function=len, ## len inbuilt
)

texts = text_splitter.split_text(raw_text)

embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

document_search = FAISS.from_texts(texts,embeddings)


from langchain_classic.chains.question_answering import load_qa_chain
# from langchain_classic.llms import genai \4

chain = load_qa_chain(ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite",google_api_key=api_key,temperature=0.7),chain_type = "stuff")
    

query = "How much experience ashish has?"
docs = document_search.similarity_search(query)
result = chain.invoke({"input_documents": docs, "question": query})
print(result['output_text'])