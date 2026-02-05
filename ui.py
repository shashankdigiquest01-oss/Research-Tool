from langchain_huggingface import HuggingFaceEndpoint ,ChatHuggingFace
from dotenv import load_dotenv
load_dotenv()
import streamlit as st


llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",  #Best But limited 
    task="text-generation",

                                          # 🔥 Core generation controls
    max_new_tokens=1512, 
    temperature=0.3,
    # top_p=0.9,
    # top_k=50,
    # repetition_penalty=1.1,

    #                                          # ⚡ Performance / stability
    # do_sample=True,
    # return_full_text=False,
    
)
model=ChatHuggingFace(llm=llm,temperature=0.3)

st.header("Research Tool ")
user_input=st.text_input("Enter your prompt ")

if st.button('Summarize'):
     result=model.invoke(user_input)
     st.write(result.content)
     print(result.content)
 
st.caption("© 2026 Research Tool ~ by Shashank ❤️‍🔥")
  
#  To Run This    
#  streamlit run 4_prompt_ui.py    