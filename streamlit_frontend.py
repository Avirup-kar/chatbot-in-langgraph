import streamlit as st

with st.chat_message('user'):
    st.text('Hi')
    
with st.chat_message('assistant'):
    st.text('Hi, how can i help you?')
    
with st.chat_message('user'):
    st.text('My name is AVirup')
    
    
user_input = st.chat_input('Type here')    

if user_input:
    with st.chat_message('user'):
       st.text(user_input)