import streamlit as st
import tensorflow as tf
import torch
import pandas as pd
import numpy as np
from PIL import Image

from model_pt import RiskScoringModel, extract_first_number
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="InsurTech AI System", layout="wide")
st.title("🛡️ MULTIMODAL INSURTECH AI SYSTEM: System Oceny Szkód i Ryzyka")


@st.cache_resource
def load_models():
    try:
        tf_model = tf.keras.models.load_model("car_damage_model_v2.keras", compile=False)
    except Exception as e:
        tf_model = None
        st.error(f"Błąd ładowania modelu TF: {e}")

    pt_model = RiskScoringModel(input_size=83)
    pt_model.load_state_dict(torch.load("insurance_risk_model.pth", map_location=torch.device('cpu')))
    pt_model.eval()
    df_raw = pd.read_csv(r"C:\Users\karol\Desktop\Insurance claims data.csv")
    df_raw = df_raw.drop(columns=['policy_id'])
    df_raw['max_torque_clean'] = df_raw['max_torque'].apply(extract_first_number)
    df_raw['max_power_clean'] = df_raw['max_power'].apply(extract_first_number)
    df_raw = df_raw.drop(columns=['max_torque', 'max_power'])
    df_encoded = df_raw.replace({'Yes': 1, 'No': 0})
    df_encoded = pd.get_dummies(df_encoded, drop_first=True)
    expected_columns = df_encoded.drop(columns=['claim_status']).columns
    X = df_encoded.drop(columns=['claim_status']).values.astype(np.float32)
    scaler = StandardScaler().fit(X)
    return tf_model, pt_model, df_raw, df_encoded, expected_columns, scaler


tf_model, pt_model, df_raw, df_encoded, expected_columns, scaler = load_models()

col1, col2 = st.columns(2)

with col1:
    st.header("📸 Moduł Wizyjny (TensorFlow)")
    uploaded_image = st.file_uploader("Wgraj zdjęcie uszkodzonego pojazdu", type=["jpg", "png", "jpeg"])
    if uploaded_image:
        st.image(uploaded_image, caption="Podgląd zdjęcia", use_container_width=True)

with col2:
    st.header("📊 Moduł Ryzyka (PyTorch)")
    tab1, tab2 = st.tabs(["🗂️ Wybierz z Bazy", "✍️ Wprowadź Ręcznie (Nowy)"])

    with tab1:
        st.write("Szybki test na historycznych danych:")
        client_idx = st.number_input("ID Klienta (Indeks)", min_value=0, max_value=len(df_raw) - 1, value=15)
        st.info(
            f"Klient lat: {df_raw.iloc[client_idx]['customer_age']} | Auto lat: {df_raw.iloc[client_idx]['vehicle_age']} | Skrzynia: {df_raw.iloc[client_idx]['transmission_type']}")

        input_mode = "database"

    with tab2:
        st.write("Symulacja profilu dla nowego klienta:")
        with st.form("new_client_form"):
            c1, c2 = st.columns(2)
            with c1:
                form_cust_age = st.slider("Wiek klienta", 18, 90, 30)
                form_veh_age = st.slider("Wiek pojazdu (lata)", 0.0, 25.0, 2.5, step=0.5)
                form_engine = st.number_input("Pojemność silnika (cc)", 500, 5000, 1500)
            with c2:
                form_fuel = st.selectbox("Rodzaj paliwa", df_raw['fuel_type'].unique())
                form_trans = st.selectbox("Skrzynia biegów", df_raw['transmission_type'].unique())
                form_ncap = st.slider("Ocena NCAP (Gwiazdki)", 0, 5, 3)

            form_submitted = st.form_submit_button("Zatwierdź profil")
            if form_submitted:
                st.success("Profil zapisany. Kliknij 'Uruchom Analizę AI' na dole.")

        input_mode = "manual"

st.divider()
if st.button("🚀 Uruchom Analizę AI", type="primary", use_container_width=True):
    col_res1, col_res2 = st.columns(2)

    with col_res1:
        st.subheader("Wynik - Analiza Obrazu")
        if uploaded_image is not None and tf_model is not None:
            image = Image.open(uploaded_image).resize((224, 224))
            image_array = np.array(image).astype(np.float32)
            image_array = np.expand_dims(image_array, axis=0)

            prediction = tf_model.predict(image_array, verbose=0)[0]
            classes = ['Lekkie (Minor)', 'Średnie (Moderate)', 'Ciężkie (Severe)']
            predicted_class = classes[np.argmax(prediction)]
            confidence = np.max(prediction)

            st.success(f"**Diagnoza uszkodzeń:** {predicted_class}")
            st.info(f"**Pewność modelu:** {confidence:.2%}")
        else:
            st.warning("Proszę wgrać zdjęcie!")

    with col_res2:
        st.subheader("Wynik - Ocena Ryzyka Klienta")

        if input_mode == "database":
            client_features = df_encoded.drop(columns=['claim_status']).iloc[client_idx].values.astype(np.float32)
            client_features_scaled = scaler.transform(client_features.reshape(1, -1))

        elif input_mode == "manual":
            template_client = df_raw.drop(columns=['claim_status']).iloc[0].copy()
            template_client['customer_age'] = form_cust_age
            template_client['vehicle_age'] = form_veh_age
            template_client['displacement'] = form_engine
            template_client['fuel_type'] = form_fuel
            template_client['transmission_type'] = form_trans
            template_client['ncap_rating'] = form_ncap
            new_client_df = pd.DataFrame([template_client])
            new_client_df = new_client_df.replace({'Yes': 1, 'No': 0})
            new_client_encoded = pd.get_dummies(new_client_df)
            new_client_aligned = new_client_encoded.reindex(columns=expected_columns, fill_value=0)
            client_features_scaled = scaler.transform(new_client_aligned.values.astype(np.float32))

        with torch.no_grad():
            tensor_features = torch.tensor(client_features_scaled)
            logits = pt_model(tensor_features).squeeze()
            probability = torch.sigmoid(logits).item()

        if probability > 0.15:
            st.error(f"**Status:** WYSOKIE RYZYKO WYŁUDZENIA / SZKODY")
        else:
            st.success(f"**Status:** KLIENT BEZPIECZNY")

        st.info(f"**Prawdopodobieństwo ryzyka wyliczone przez sieć:** {probability:.2%}")