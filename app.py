import streamlit as st
import pandas as pd
import joblib

# =============================
# Konfigurasi Halaman
# =============================
st.set_page_config(
    page_title="Diamond Price Predictor",
    page_icon="💎",
    layout="wide"
)

# =============================
# Load Model
# =============================
model = joblib.load("modell.pkl")

# =============================
# Header
# =============================
st.title("💎 Diamond Price Prediction App")
st.write("Gunakan aplikasi ini untuk memprediksi harga berlian berdasarkan karakteristiknya.")

st.divider()

# =============================
# Sidebar Input
# =============================
st.sidebar.header("Input Diamond Features")

carat = st.sidebar.number_input("Carat", 0.1, 5.0, 0.5)

cut = st.sidebar.selectbox(
    "Cut",
    ["Fair","Good","Very Good","Premium","Ideal"]
)

color = st.sidebar.selectbox(
    "Color",
    ["D","E","F","G","H","I","J"]
)

clarity = st.sidebar.selectbox(
    "Clarity",
    ["I1","SI2","SI1","VS2","VS1","VVS2","VVS1","IF"]
)

depth = st.sidebar.number_input("Depth", 40.0, 80.0, 60.0)
table = st.sidebar.number_input("Table", 40.0, 100.0, 55.0)

x = st.sidebar.number_input("Length (x)", 0.0, 10.0, 5.0)
y = st.sidebar.number_input("Width (y)", 0.0, 10.0, 5.0)
z = st.sidebar.number_input("Depth (z)", 0.0, 10.0, 3.0)

# =============================
# Encoding
# =============================
cut_map = {"Fair":0,"Good":1,"Very Good":2,"Premium":3,"Ideal":4}
color_map = {"D":0,"E":1,"F":2,"G":3,"H":4,"I":5,"J":6}
clarity_map = {"I1":0,"SI2":1,"SI1":2,"VS2":3,"VS1":4,"VVS2":5,"VVS1":6,"IF":7}

cut = cut_map[cut]
color = color_map[color]
clarity = clarity_map[clarity]

# =============================
# Layout Kolom
# =============================
col1, col2 = st.columns(2)

with col1:
    st.subheader("Input Data")
    st.write({
        "Carat": carat,
        "Cut": cut,
        "Color": color,
        "Clarity": clarity,
        "Depth": depth,
        "Table": table,
        "x": x,
        "y": y,
        "z": z
    })

with col2:
    st.subheader("Prediction")

    if st.button("Predict Price"):

        input_data = pd.DataFrame([[
            carat,cut,color,clarity,depth,table,x,y,z
        ]], columns=[
            "carat","cut","color","clarity",
            "depth","table","x","y","z"
        ])

        prediction = model.predict(input_data)

        st.success(f"Estimated Diamond Price: ${prediction[0]:,.2f}")

st.divider()

st.caption("Machine Learning Model Deployment using Streamlit")