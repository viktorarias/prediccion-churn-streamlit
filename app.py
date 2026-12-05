"""App web de predicción de churn · Trabajo Final (Avance 4) · Victor Arias.

Usa el pipeline final del Avance 3 (preparar -> balancear -> Gradient Boosting),
guardado en modelo_final_churn.pkl. La app recibe los datos del cliente en el
formato original del dataset y aplica las mismas reglas fijas del Avance 2.
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Predicción de churn", page_icon="📉", layout="centered")

UMBRAL = 0.5  # el modelo clasifica como "cancela" desde 0,5
SERVICIOS = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
BINARIAS = ['Partner', 'Dependents', 'PaperlessBilling'] + SERVICIOS
ORIGINALES = ['SeniorCitizen', 'Partner', 'Dependents', 'tenure', 'InternetService', 'Contract',
              'PaperlessBilling', 'PaymentMethod', 'MonthlyCharges'] + SERVICIOS


@st.cache_resource
def cargar_modelo():
    paquete = joblib.load("modelo_final_churn.pkl")
    return paquete["pipeline"], paquete["columnas"]


def reglas_fijas(X):
    """Mismas reglas del Avance 2: no aprenden de los datos, por eso no generan fuga."""
    X = X.drop(columns=['customerID', 'Churn', 'TotalCharges', 'gender', 'PhoneService', 'MultipleLines'],
               errors='ignore').copy()
    X[SERVICIOS] = X[SERVICIOS].replace('No internet service', 'No')
    X[BINARIAS] = (X[BINARIAS] == 'Yes').astype(int)
    X['Contract'] = X['Contract'].map({'Month-to-month': 0, 'One year': 1, 'Two year': 2})
    return X


def nivel_riesgo(p):
    if p >= UMBRAL:
        return "Alto", "🔴", "Contactar ya con una oferta de retención: migración a contrato anual con descuento o servicio adicional sin costo."
    if p >= 0.30:
        return "Medio", "🟠", "Seguimiento preventivo: encuesta de satisfacción y beneficio de fidelización en la próxima factura."
    return "Bajo", "🟢", "No requiere acción de retención; mantener la comunicación habitual."


modelo, columnas = cargar_modelo()

st.title("📉 Predicción de abandono de clientes")
st.write("Estime la probabilidad de que un cliente de telecomunicaciones **cancele su servicio**. "
         "Modelo: Gradient Boosting (recall en prueba ≈ 0,82; AUC 0,84).")

tab_uno, tab_lote = st.tabs(["Un cliente", "Varios clientes (CSV)"])

# ------------------------------------------------------------------ un cliente
with tab_uno:
    SI_NO = {"Sí": "Yes", "No": "No"}

    st.subheader("Perfil")
    c1, c2, c3 = st.columns(3)
    senior = c1.selectbox("Adulto mayor (65+)", ["No", "Sí"])
    pareja = c2.selectbox("Tiene pareja", ["No", "Sí"])
    dependientes = c3.selectbox("Personas a cargo", ["No", "Sí"])

    st.subheader("Contrato y pago")
    c1, c2 = st.columns(2)
    contrato = c1.selectbox("Tipo de contrato", ["Mes a mes", "Un año", "Dos años"])
    pago = c2.selectbox("Medio de pago", ["Cheque electrónico", "Cheque por correo",
                                          "Transferencia bancaria (automática)", "Tarjeta de crédito (automática)"])
    c1, c2, c3 = st.columns(3)
    antiguedad = c1.number_input("Antigüedad (meses)", min_value=0, max_value=120, value=12, step=1)
    cargo = c2.number_input("Cargo mensual (USD)", min_value=0.0, max_value=200.0, value=70.0, step=0.5)
    sin_papel = c3.selectbox("Factura sin papel", ["Sí", "No"])

    st.subheader("Servicios")
    internet = st.selectbox("Servicio de internet", ["Fibra óptica", "DSL", "Sin internet"])
    sin_internet = internet == "Sin internet"
    if sin_internet:
        st.caption("Sin internet, los servicios adicionales no aplican.")
    nombres = {"OnlineSecurity": "Seguridad en línea", "OnlineBackup": "Respaldo en línea",
               "DeviceProtection": "Protección de equipos", "TechSupport": "Soporte técnico",
               "StreamingTV": "TV por streaming", "StreamingMovies": "Películas por streaming"}
    servicios = {}
    cols = st.columns(3)
    for i, (col, etiqueta) in enumerate(nombres.items()):
        marcado = cols[i % 3].checkbox(etiqueta, disabled=sin_internet, key=col)
        servicios[col] = "Yes" if (marcado and not sin_internet) else "No"

    if st.button("Predecir", type="primary", use_container_width=True):
        crudo = pd.DataFrame([{
            "SeniorCitizen": 1 if senior == "Sí" else 0,
            "Partner": SI_NO[pareja], "Dependents": SI_NO[dependientes],
            "tenure": antiguedad, "MonthlyCharges": cargo, "PaperlessBilling": SI_NO[sin_papel],
            "InternetService": {"Fibra óptica": "Fiber optic", "DSL": "DSL", "Sin internet": "No"}[internet],
            "Contract": {"Mes a mes": "Month-to-month", "Un año": "One year", "Dos años": "Two year"}[contrato],
            "PaymentMethod": {"Cheque electrónico": "Electronic check", "Cheque por correo": "Mailed check",
                              "Transferencia bancaria (automática)": "Bank transfer (automatic)",
                              "Tarjeta de crédito (automática)": "Credit card (automatic)"}[pago],
            **servicios,
        }])
        p = modelo.predict_proba(reglas_fijas(crudo)[columnas])[0, 1]
        nivel, icono, accion = nivel_riesgo(p)

        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("Probabilidad de cancelar", f"{p:.1%}".replace(".", ","))
        c2.metric("Nivel de riesgo", f"{icono} {nivel}")
        st.progress(float(p))
        st.info(f"**Acción sugerida:** {accion}")

        # Señales coherentes con el análisis de relaciones del Avance 2
        senales = []
        if contrato == "Mes a mes":
            senales.append("Contrato mes a mes: la variable más asociada con la cancelación.")
        if antiguedad < 12:
            senales.append("Cliente nuevo (menos de un año): el riesgo baja a medida que crece la antigüedad.")
        if internet == "Fibra óptica":
            senales.append("Fibra óptica: es el servicio con mayor tasa de cancelación en los datos.")
        if pago == "Cheque electrónico":
            senales.append("Paga con cheque electrónico: el medio de pago con más cancelaciones.")
        if not sin_internet and servicios["TechSupport"] == "No" and servicios["OnlineSecurity"] == "No":
            senales.append("Sin soporte técnico ni seguridad en línea.")
        if senales:
            st.write("**Señales de riesgo de este perfil:**")
            for s in senales:
                st.write(f"- {s}")

# ------------------------------------------------------------------ lote (CSV)
with tab_lote:
    st.write("Suba un CSV con el **formato original del dataset** (mismas columnas y valores en inglés). "
             "Columnas necesarias: " + ", ".join(f"`{c}`" for c in ORIGINALES) + ".")
    archivo = st.file_uploader("Archivo CSV", type="csv")
    if archivo is not None:
        datos = pd.read_csv(archivo)
        faltan = [c for c in ORIGINALES if c not in datos.columns]
        if faltan:
            st.error("Faltan columnas: " + ", ".join(faltan))
        else:
            X = reglas_fijas(datos)[columnas]
            if X.isna().any().any():
                st.error("Hay valores vacíos o categorías no permitidas; revise el archivo.")
            else:
                prob = modelo.predict_proba(X)[:, 1]
                resultado = datos.copy()
                resultado["Prob_cancelar"] = prob.round(3)
                resultado["Prediccion"] = ["Cancela" if p >= UMBRAL else "Se queda" for p in prob]
                resultado["Riesgo"] = [nivel_riesgo(p)[0] for p in prob]
                resultado = resultado.sort_values("Prob_cancelar", ascending=False)
                c1, c2 = st.columns(2)
                c1.metric("Clientes evaluados", len(resultado))
                c2.metric("En riesgo alto", int((prob >= UMBRAL).sum()))
                st.dataframe(resultado, use_container_width=True)
                st.download_button("Descargar resultados", resultado.to_csv(index=False).encode("utf-8"),
                                   "predicciones_churn.csv", "text/csv")

st.caption("Trabajo Final · Análisis de Datos con IA · UPB 2026 · Victor Arias")
