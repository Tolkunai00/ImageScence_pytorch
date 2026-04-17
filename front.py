import streamlit as st
import requests

st.title("Image Scence Project")
st.header("Загрузить фотографию")


api_url = "http://127.0.0.1:8006/predict"
file = st.file_uploader("Выберите изображение", type=["png", "jpg", "jpeg"])
if file is not None:
    st.image(file, caption="Загруженное изображение", width=250)
    if st.button("Predict"):
        try:
            files = {"image": file}
            response = requests.post(api_url, files=files, timeout=10)
            if response.status_code == 200:
                result = response.json()
                st.success(f"Prediction: {result['predict']}")
            else:
                st.error(f"API ошибка: {response.status_code}")
        except requests.exceptions.RequestException:
            st.error("Не удалось подключиться к API.")