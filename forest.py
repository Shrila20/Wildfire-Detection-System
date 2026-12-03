import pandas as pd
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import folium

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from geopy.geocoders import Nominatim


# =========================
# LOAD DATA
# =========================
def load_data():
    path = 'data/*.txt'
    files = glob.glob(path)

    if not files:
        raise FileNotFoundError("No data files found in 'data/' folder")

    df_list = [pd.read_csv(f) for f in files]
    df = pd.concat(df_list, ignore_index=True)

    return df


# =========================
# PREPROCESS
# =========================
def preprocess(df):
    df['acq_date'] = pd.to_datetime(df['acq_date'])
    df['day_of_year'] = df['acq_date'].dt.dayofyear

    def define_risk(frp):
        if frp > 50:
            return 2
        elif frp > 20:
            return 1
        else:
            return 0

    df['risk_level'] = df['frp'].apply(define_risk)

    return df


# =========================
# TRAIN MODEL
# =========================
def train_model(df):
    features = ['latitude', 'longitude', 'day_of_year', 'confidence']
    X = df[features]
    y = df['risk_level']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print(classification_report(y_test, y_pred))

    return model, X_test, y_test, y_pred


# =========================
# VISUALIZATION
# =========================
def plot_scatter(df):
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x='longitude',
        y='latitude',
        hue='risk_level',
        palette='YlOrRd',
        alpha=0.5
    )
    plt.title('Wildfire Distribution')
    plt.show()


def plot_confusion(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['Low', 'Medium', 'High']
    )
    disp.plot(cmap='YlOrRd')
    plt.title('Confusion Matrix')
    plt.show()


# =========================
# PREDICTION
# =========================
def predict_fire_risk(model, lat, lon, date):
    doy = pd.to_datetime(date).dayofyear

    input_data = pd.DataFrame([[lat, lon, doy, 80]],
        columns=['latitude', 'longitude', 'day_of_year', 'confidence'])

    pred = model.predict(input_data)[0]

    labels = {0: "Low", 1: "Medium", 2: "High"}
    return labels[pred]


def predict_by_place(model, place, date):
    geolocator = Nominatim(user_agent="wildfire_app")
    location = geolocator.geocode(place)

    if location:
        risk = predict_fire_risk(model, location.latitude, location.longitude, date)
        print(f"{place} → {risk} risk")
    else:
        print("Place not found")


# =========================
# MAIN
# =========================
def main():
    df = load_data()
    df = preprocess(df)

    model, X_test, y_test, y_pred = train_model(df)

    plot_scatter(df)
    plot_confusion(y_test, y_pred)

    # Example predictions
    print("\nExample Predictions:")
    print(predict_fire_risk(model, 22.9, 83.3, '2026-05-01'))

    predict_by_place(model, "Chandrapur, Maharashtra", "2026-05-10")


if __name__ == "__main__":
    main()