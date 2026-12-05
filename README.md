# Predicción de abandono de clientes (churn) · Streamlit

App web del **Trabajo Final** de *Análisis de Datos con IA* (Maestría en Ingeniería, UPB 2026), numeral 5 de CRISP-DM: despliegue.

Estima la probabilidad de que un cliente de telecomunicaciones cancele su servicio con el modelo final del Avance 3: un pipeline de scikit-learn/imbalanced-learn (preparar → balancear → **Gradient Boosting**). En el conjunto de prueba tiene un recall de 0,82 y un AUC de 0,84.

## Archivos
| Archivo | Contenido |
|---|---|
| `app.py` | App Streamlit con dos modos: un cliente (formulario) o varios clientes (CSV) |
| `modelo_final_churn.pkl` | Pipeline entrenado y lista de las 15 columnas que espera |
| `requirements.txt` | Versiones fijas (scikit-learn 1.9.1, la misma con la que se guardó el modelo) |
| `Avance4_Despliegue_Streamlit.ipynb` | Notebook de Colab para construir y probar la app |

## Ejecutar localmente
```bash
pip install -r requirements.txt
streamlit run app.py
```
Python 3.13.

Datos: Telco Customer Churn (IBM, Kaggle).
