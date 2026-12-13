# FOOTBALL-IQ
FootballIQ is an interactive Streamlit application that predicts a football match outcome as a **home win**, **draw**, or **away win**. It uses a Decision Tree classifier trained on match, team, league, season, and team-rating data.

## Features

- Predict home win, draw, or away win outcomes
- Select home and away teams from the dataset
- Choose a league and season
- Enter a rating for each team
- View the model's predicted outcome and class probabilities
- Switch between the match predictor and project information
- Run entirely in a local browser

## How It Works

The training script builds a machine-learning dataset from `data/scraped_dataset.csv` using these pre-match features:

- League division
- Season
- Home team
- Away team
- Home team rating
- Away team rating

The target variable uses the following labels:

- `H` - Home win
- `D` - Draw
- `A` - Away win

Categorical features are converted with one-hot encoding. Missing ratings are replaced with the median, and missing categorical values are filled with `Unknown`. A `DecisionTreeClassifier` is then trained and saved with Joblib.

The application loads the saved model and feature columns, encodes user input consistently, and displays the predicted outcome with probabilities.

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Project Structure

```text
Footballmatch iq/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── scraped_dataset.csv
└── models/
    ├── decision_tree_model.pkl
    └── model_columns.pkl
```

## Requirements

- Python 3.10 or later recommended
- `pip`
- A modern web browser

## Installation

Clone or download the project, open a terminal in the project directory, and create a virtual environment.

### Windows (PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks the activation script, use Command Prompt instead:

```bat
venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS or Linux

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the App

From the project directory:

```bash
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`, and open the app in your default browser.

## Make a Prediction

1. Open the **Match Predictor** page.
2. Select a home team and an away team.
3. Enter team ratings from `0.0` to `10.0`.
4. Select a league division and season.
5. Click **PREDICT MATCH OUTCOME**.
6. Review the predicted result and probability bar chart.

The two teams must be different.

## Retrain the Model

To retrain using `data/scraped_dataset.csv`:

```bash
python train_model.py
```

The script:

1. Loads the scraped dataset.
2. Removes rows without a result label.
3. Fills missing values.
4. Encodes categorical features.
5. Splits the data into 80% training and 20% test sets.
6. Trains the Decision Tree classifier.
7. Prints accuracy, classification metrics, and the confusion matrix.
8. Saves:
   - `models/decision_tree_model.pkl`
   - `models/model_columns.pkl`

The current app reports a test accuracy of **61.83%**. Accuracy can change if the dataset or training configuration is modified.

## Model Configuration

The trained classifier uses:

- Criterion: `gini`
- Maximum depth: `10`
- Minimum samples for a split: `10`
- Minimum samples in a leaf: `5`
- Random state: `42`

## Dataset

The app uses `data/scraped_dataset.csv`. It contains 109 columns and 16,688 rows in the current project. The trained model uses only six selected features from it.

After retraining, ensure the dataset's column names match `train_model.py`, especially:

- `league_division`
- `season`
- `home_team`
- `away_team`
- `home_team_rating`
- `away_team_rating`
- `result`

## Limitations

- Predictions are experimental and should not be treated as guaranteed outcomes.
- The model considers only league, season, teams, and team ratings.
- It does not use live form, injuries, tactics, weather, lineups, or in-match events.
- Draw prediction may be less reliable than the remaining classes.
- Performance depends on the quality and coverage of the dataset.

## Troubleshooting

### Streamlit is not recognized

Activate the virtual environment, then install the requirements:

```bash
python -m pip install -r requirements.txt
```

### Model or dataset is not found

Run the app and training script from the project directory so relative paths such as `models/` and `data/` resolve correctly.

### App predicts the wrong feature columns

Retrain the model after changing the selected features or dataset schema:

```bash
python train_model.py
```
