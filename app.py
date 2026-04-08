import streamlit as st
import torch
from gpt import GPTLanguageModel # Ensure your model class is importable

st.set_page_config(page_title="My Mini-GPT", page_icon="🤖")

# --- LOAD MODEL ---
@st.cache_resource() # This ensures the model only loads ONCE
def load_model():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # Initialize model with the same hyperparameters used during training
    model = GPTLanguageModel() 
    model.load_state_dict(torch.load('model.pth', map_location=device))
    model.to(device)
    model.eval()
    return model, device

model, device = load_model()

# --- UI ELEMENTS ---
st.title("🤖 My 10.7M GPT Laboratory")
st.markdown("This model was trained to mimic the style of your dataset.")

user_input = st.text_input("Enter a prompt to start the generation:", "Once upon a time")
max_tokens = st.slider("Length of generation", 50, 500, 200)

if st.button("Generate Text"):
    with st.spinner("Thinking..."):
        # Convert text to tokens (use your repo's encode function)
        context = torch.tensor([encode(user_input)], dtype=torch.long, device=device)
        
        # Generate from the model
        output_tokens = model.generate(context, max_new_tokens=max_tokens)[0].tolist()
        result = decode(output_tokens)
        
        st.subheader("Model Output:")
        st.write(result)
