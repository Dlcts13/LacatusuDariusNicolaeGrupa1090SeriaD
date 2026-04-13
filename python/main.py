import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
import statsmodels.api as sm
import geopandas as gpd
import streamlit as st
import matplotlib.colors as colors

# df_raw= pd.read_excel("C:\\Users\\Darius Lacatusu\\Desktop\\pps\\res\\vanzari.xlsx")
# "C:\Users\Darius Lacatusu\Desktop\pps\python\main.py"

# print(df_raw.head())
# print("--------------------")
# print(df_raw.info())
# print("--------------------")
# print(df_raw.describe())
# print("--------------------")
# print(df_raw.describe(include='all'))
# print("--------------------")

st.set_page_config(page_title="Analiza Date Vanzari", layout="wide")
st.title("Analiza Date Vanzari")


@st.cache_data
def load_data():
    df = pd.read_excel("C:\\Users\\Darius Lacatusu\\Desktop\\pps\\res\\vanzari.xlsx")
    df['StockCode']=df["StockCode"].astype(str)
    df['InvoiceNo']= df["InvoiceNo"].astype(str)
    return df

df_raw = load_data()

sectiuni = [
    "0. Home",
    "1. Curatare date",
    "2. Analiza Exploratorie",
    "3. Harta vanzarilor",
    "4. Clusterizare",
    "5. Regresie"
]

section = st.sidebar.radio("Navigare sectiune", sectiuni)


if section == "0. Home":
    st.header("Header date initiale")
    st.dataframe(df_raw.head())
    st.subheader("Descriere date initiale")
    st.dataframe(df_raw.describe(include='all'))

elif section == "1. Curatare date":
    st.header("1. Valori problematice")
    st.subheader("Header date initiale")
    st.dataframe(df_raw.head())
    st.subheader("Descriere date initiale")
    st.dataframe(df_raw.describe(include='all'))

    st.write("Curatarea datelor")
    df_clean =df_raw.dropna(subset=["CustomerID"])
    df_clean= df_clean[(df_clean["Quantity"] > 0) & (df_clean["UnitPrice"] > 0)]

    df_clean= df_clean.copy()
    df_clean["Revenue"]= df_clean["Quantity"]*df_clean["UnitPrice"]

    st.success(f"Valori problematice eliminate Randuri initiale:{len(df_raw)}, Randuri ramase:{len(df_clean)}")
    st.dataframe(df_clean.head())
    st.session_state["df_clean"] = df_clean



elif section=="2. Analiza Exploratorie":
    st.header("2. Statistici")

    if "df_clean" not in st.session_state:
        st.warning("trebuie curatate datele")
    else:
        df=st.session_state["df_clean"]
        st.subheader("Vanzari totale pe tara")
        sales_by_country= df.groupby("Country")["Revenue"].sum().reset_index()
        sales_by_country= sales_by_country.sort_values(by="Revenue",ascending=False)

        col1,col2=st.columns(2)
        with col1:
            st.dataframe(sales_by_country.head(10))
        with col2:
            st.bar_chart(sales_by_country.set_index("Country").head(10))

elif section == "3. Harta vanzarilor":
    st.header("3. Analiza harta")

    if "df_clean" not in st.session_state:
        st.warning("trebuie curatate datele")
    else:
        df = st.session_state["df_clean"]
        country_revenue = df.groupby("Country")["Revenue"].sum().reset_index()
        url = "https://raw.githubusercontent.com/python-visualization/folium/master/examples/data/world-countries.json"
        world = gpd.read_file(url)
        country_revenue["Country"] = country_revenue["Country"].replace(
            {"United Kingdom": "United Kingdom", "EIRE": "Ireland"})
        world_data = world.merge(country_revenue, how="left", left_on="name", right_on="Country")
        fig, ax = plt.subplots(1, 1, figsize=(15, 10))


        vmin = world_data["Revenue"].min()
        vmax = world_data["Revenue"].max()

        world_data.plot(column="Revenue", ax=ax, legend=True,
                        legend_kwds={"label": "Venit Total", "orientation": "horizontal", "shrink": 0.5},
                        cmap="OrRd",
                        missing_kwds={"color": "lightgrey", "label": "Fără vânzări"},
                        norm=colors.LogNorm(vmin=vmin, vmax=vmax))

        ax.set_axis_off()
        st.pyplot(fig)

elif section == "4. Clusterizare":
    st.header("4. Segmentare Clienti")

    if 'df_clean' not in st.session_state:
        st.warning("trebuie curatate datele")
    else:
        df = st.session_state["df_clean"]
        customer_data = df.groupby("CustomerID").agg({
            "Revenue": "sum",
            "Quantity": "sum"
        }).reset_index()
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(customer_data[["Revenue", "Quantity"]])
        st.dataframe(pd.DataFrame(scaled_features, columns=["Revenue_Scaled", "Quantity_Scaled"]).head())

        num_clusters= st.slider("Selectare nr clustere:", 2, 6, 3)
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
        customer_data["Cluster"] = kmeans.fit_predict(scaled_features)

        fig, ax = plt.subplots(figsize=(10, 6))
        scatter = ax.scatter(customer_data["Quantity"], customer_data["Revenue"], c=customer_data["Cluster"],
                             cmap='viridis')
        ax.set_xlabel("Cantiate toatla")
        ax.set_ylabel("venit total")
        ax.set_title("Segmentarea clienti")
        st.pyplot(fig)

elif section == "5. Regresie":
    st.header("5. Regresie multipla")

    if 'df_clean' not in st.session_state:
        st.warning("trebuie curatate datele")
    else:
        df = st.session_state["df_clean"]
        Y = df["Revenue"]
        X = df[["Quantity", "UnitPrice"]]
        X = sm.add_constant(X)

        model = sm.OLS(Y, X).fit()
        st.text(model.summary())