# Merseyside Crime Prediction

A Python project that loads Merseyside crime data, visualizes crime density using Folium heatmaps, and trains machine learning models to classify crime categories based on geolocation and time.

## Features
- Fetches crime data from the UK Police API with local CSV caching
- Provides a fallback mock dataset for offline use
- Compares Random Forest and Gradient Boosting classifiers
- Shows feature importance and model performance metrics
- Includes a Tkinter GUI and interactive Folium map visualization

## Files
- `Mersyside_Crime_Prediction.py`: main application script
- `merseyside_crime_data.csv`: cached crime dataset
- `merseyside_prediction_map.html`: generated map visualization
- `main.py`, `Ants.py`, `SeminarTask.py`: additional project files

## Getting Started
1. Create and activate a Python virtual environment
2. Install dependencies:
   ```bash
   pip install pandas numpy requests folium matplotlib scikit-learn
   ```
3. Run the application:
   ```bash
   python Mersyside_Crime_Prediction.py
   ```

## License
This project is ready to add to a GitHub portfolio as a data science / machine learning showcase.
