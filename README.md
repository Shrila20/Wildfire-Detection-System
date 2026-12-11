# Wildfire Detection and Risk Prediction System

## Project Overview
A Python-based Wildfire Detection and Risk Prediction System that uses Machine Learning and satellite fire data to identify and classify potential wildfire risk levels.

The project uses a Random Forest Classifier to analyse geographical coordinates, date information and confidence values to categorise fire risk as Low, Medium or High.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Random Forest Classifier
- Streamlit
- Folium
- Matplotlib
- Seaborn
- Plotly
- NASA FIRMS API

## Key Features
- **Wildfire Risk Prediction:** Classifies fire risk into Low, Medium and High categories.
- **Machine Learning:** Uses a Random Forest Classifier trained on fire-related datasets.
- **Location-Based Prediction:** Accepts place names or geographical coordinates.
- **Date-Based Analysis:** Uses date information as a model input.
- **Real-Time Fire Data:** Retrieves recent satellite fire observations through NASA FIRMS.
- **Interactive Maps:** Displays nearby fire locations using Folium.
- **Model Evaluation:** Includes accuracy reports and confusion matrix visualisation.

## Machine Learning Approach
The project uses a Random Forest Classifier with 100 estimators.

**Input Features:**
- Latitude
- Longitude
- Day of Year
- Confidence

**Risk Classification:**
- Low Risk: FRP ≤ 20
- Medium Risk: 20 < FRP ≤ 50
- High Risk: FRP > 50

The dataset is divided into training and testing sets using an 80:20 split.

## Project Structure

```text
Wildfire-Detection-System/
│
├── data/
├── app.py
├── forest.py
├── Untitled13.ipynb
└── README.md
```

## Screenshots

### Application Interface

![Wildfire Prediction](Screenshots/Predict.png)

![Recent Fire Activity](Screenshots/Recent.png)

### Model Visualizations

![Wildfire Distribution](Screenshots/Wildfire_Distribution.png)

![Feature Importance](Screenshots/Feature_Importance.png)

![Confusion Matrix](Screenshots/Confusion_Matrix.png)

## Project Objective
To explore how Machine Learning, satellite data and geographical visualisation can be combined to support wildfire monitoring and risk analysis.

## Author
Shrila Naik Tari

GitHub: https://github.com/Shrila20
