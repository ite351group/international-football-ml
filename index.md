# Predicting International Football Match Outcomes Using Machine Learning

**Group Members**

| Name | Department | University | Email |
|---|---|---|---|
| Tan Shaun Darran | Department of Electrical and Electronic Engineering | Nanyang Technological University | DTAN163@e.ntu.edu.sg |
| Chiang Jun Han | Department of Electrical and Electronic Engineering | Nanyang Technological University | jchiang009@e.ntu.edu.sg |
| Tang Bin | Department of Information Systems | Hanyang University | tangbin9@hanyang.ac.kr |

---

# Table of Contents

1. [Introduction](#i-introduction)
2. [Datasets](#ii-datasets)
3. [Methodology](#iii-methodology)
4. [Evaluation and Analysis](#iv-evaluation--analysis)
5. [Related Work](#v-related-work)
6. [Conclusion and Discussion](#vi-conclusion--discussion)
7. [References](#references)

Video/Audio link:[https://youtu.be/zp5pW7HH_Ec](https://youtu.be/zp5pW7HH_Ec)

---

# I. Introduction

## 1.1 Background and Motivation

Football is one of the most popular sports worldwide, with international matches involving national teams from different regions and competitive levels. Match outcomes are influenced by various factors, including historical team performance, recent form, home advantage, tournament conditions and previous encounters between teams.

With the increasing availability of historical football data, machine learning provides an opportunity to identify patterns in match results and develop predictive models. By learning from previous matches, classification algorithms can estimate the likely outcome of an upcoming fixture.

This project explores how machine learning techniques can be applied to historical international football match data to predict whether the home team wins, the match ends in a draw, or the away team wins.

## 1.2 Research Question

How accurately can machine learning models predict international football match outcomes using historical team performance and match context?

## 1.3 Project Objectives

The objectives of this project are:

- To explore historical international football match data and identify relevant patterns.
- To investigate factors such as recent team performance, home advantage and historical match records.
- To develop machine learning models for predicting international football match outcomes.
- To compare the performance of Logistic Regression, Random Forest and Extra Trees.
- To evaluate the strengths and limitations of using historical match data for football prediction.

## 1.4 Project Scope

This project focuses on predicting three possible match outcomes:

- **Home Win:** The home team scores more goals than the away team.
- **Draw:** Both teams score the same number of goals.
- **Away Win:** The away team scores more goals than the home team.

The project uses historical international football results to construct pre-match features and train supervised machine learning classification models.

---

# II. Datasets

## 2.1 Dataset Source

The dataset used in this project is the **International Football Results** dataset, obtained from Kaggle.

**Dataset link:** [International Football Results – Kaggle](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017)

The Kaggle dataset page is currently titled **International football results from 1872 to 2026**. Although the URL retains its original `1872-to-2017` slug, the dataset page has since been updated to reflect the extended historical coverage.

The version of `results.csv` used in this project contains **49,945 international football match records**, covering the period from **30 November 1872 to 6 October 2026**.

The dataset includes historical information about match dates, participating teams, scores, tournaments and match locations. These records provide the historical information required to investigate patterns in international football and develop predictive models.

## 2.2 Dataset Description

The Kaggle dataset contains four CSV files:

| File | Description |
|---|---|
| `results.csv` | Historical international match results, including teams, scores and tournament information |
| `goalscorers.csv` | Information about individual goal scorers |
| `shootouts.csv` | Penalty shootout results |
| `former_names.csv` | Historical team names and their corresponding dates |

Our project primarily uses `results.csv` because it contains the match-level information required for outcome prediction.

The dataset contains **49,945 match records**, covering the period from **30 November 1872 to 6 October 2026**.

The prediction models use matches from 1990 onwards, while earlier matches are retained to initialise historical team statistics and Elo ratings.

## 2.3 Dataset Features

The original `results.csv` contains the following attributes:

| Feature | Description |
|---|---|
| `date` | Date of the match |
| `home_team` | Home team |
| `away_team` | Away team |
| `home_score` | Goals scored by the home team |
| `away_score` | Goals scored by the away team |
| `tournament` | Type of tournament or competition |
| `city` | City where the match took place |
| `country` | Country where the match took place |
| `neutral` | Whether the match was played at a neutral venue |

These attributes provide the information required to examine match outcomes and construct additional predictive features.

## 2.4 Data Preparation

Before applying machine learning algorithms, the dataset was inspected and prepared using Python and Pandas.

The preparation process included:

- Loading the historical match records from `results.csv`.
- Converting match dates into datetime format.
- Checking for missing values and duplicate records.
- Converting match scores into numerical values.
- Creating the target variable based on the comparison between home and away scores.
- Sorting match records chronologically to ensure that historical information was used correctly.

The dataset contained 49,945 records, with no exact duplicate rows or missing values in the required columns used by the modelling pipeline.

The target variable was generated by comparing the two teams' scores. Each match was assigned one of three labels: `home_win`, `draw` or `away_win`.

For model development, 32,821 matches from 1990 onwards were used as prediction samples. Matches before 1990 were used only to establish historical team statistics and ratings.

---

# III. Methodology

## 3.1 Project Workflow

The project follows a supervised machine learning workflow consisting of the following stages:

1. Data collection and inspection.
2. Exploratory data analysis.
3. Data preprocessing.
4. Feature engineering.
5. Model development and training.
6. Model evaluation and comparison.

The models learn from historical match records containing known outcomes. Once trained, they are evaluated using later matches that were not included in the training data.

## 3.2 Supervised Learning and Classification

This project uses **supervised machine learning**, where a model learns the relationship between input features and known output labels from historical data.

The input features describe the teams' previous performance and match conditions. The output is the actual result of the match.

Since the objective is to predict one of three categories rather than a continuous numerical value, this is a **multi-class classification problem** rather than a regression problem.

The three prediction classes are:

- Home Win
- Draw
- Away Win

The models learn patterns from the training dataset and use these patterns to classify matches in the test dataset.

## 3.3 Feature Engineering

Feature engineering involves transforming raw data into useful input variables that help machine learning models identify patterns.

Instead of relying only on the original match information, we constructed additional features using historical team performance.

All historical features are calculated using information available before the match being predicted.

### 3.3.1 Historical Team Performance

The following statistics were calculated separately for the home and away teams:

| Feature | Description |
|---|---|
| Previous Matches Played | Number of previous international matches |
| Win Rate | Proportion of previous matches won |
| Points Per Game | Average points earned per previous match |
| Goals For Per Game | Average goals scored per previous match |
| Goals Against Per Game | Average goals conceded per previous match |
| Goal Difference Per Game | Average difference between goals scored and conceded |

For points per game, a win is assigned 3 points, a draw 1 point and a loss 0 points.

These statistics provide an indication of each team's historical performance.

### 3.3.2 Recent Team Form

Recent performance may provide a more current indication of team strength than overall historical statistics.

We therefore calculated:

- **Form 5:** Average points earned across the previous five matches.
- **Form 10:** Average points earned across the previous ten matches.

These features allow the models to consider changes in team performance over time.

### 3.3.3 Rest Days

Rest days represent the number of days between a team's previous match and the match being predicted.

This feature provides a measure of how recently each team played and may help capture differences in recovery time.

### 3.3.4 Head-to-Head Statistics

Historical encounters between the two participating teams were also considered.

The engineered head-to-head features include:

- Number of previous encounters.
- Historical points per game for the home team against the away team.
- Historical home-team win rate in those encounters.

These features allow the models to consider previous results between the same opponents.

### 3.3.5 Elo Ratings

Elo ratings provide a numerical estimate of a team's relative strength based on previous match results.

Each team begins with an initial Elo rating of 1500. After each match, the ratings are adjusted according to the difference between the expected and actual outcomes.

The implementation uses a K-factor of 30 and applies a 60-point home advantage adjustment when the match is not played at a neutral venue.

The engineered Elo features include:

- Home team Elo rating.
- Away team Elo rating.
- Difference between the two Elo ratings.
- Expected home-team score based on the Elo ratings.

The Elo expectancy represents an expected match score, where a win is worth 1, a draw 0.5 and a loss 0. It is not treated as a direct three-class win probability.

### 3.3.6 Match Context

The following original match attributes were also retained:

- Tournament type.
- Whether the match is played at a neutral venue.

The tournament and neutral-venue attributes provide additional context that may influence match outcomes.

## 3.4 Data Preprocessing

Machine learning algorithms require input data to be represented in a suitable numerical format.

We applied different preprocessing techniques depending on the type of feature.

### Numerical Features

Numerical features were processed using:

1. **Median Imputation:** Missing historical statistics were replaced using the median values calculated from the training data.
2. **Standardisation:** StandardScaler was used to scale numerical features to a comparable range.

### Categorical Features

Tournament type and neutral-venue information were processed using:

1. **Most Frequent Imputation:** Missing categorical values were replaced using the most frequent category in the training data.
2. **One-Hot Encoding:** Categorical values were converted into numerical indicator variables so that the machine learning algorithms could process them.

The preprocessing steps were fitted using the training data only. The fitted transformations were then applied to the test data to prevent information from the test set influencing training.

## 3.5 Machine Learning Models

We implemented and compared three supervised classification algorithms using the Scikit-learn library. A Dummy Classifier was also included as a baseline to provide a reference point for evaluating the machine learning models.

### 3.5.1 Logistic Regression

Logistic Regression is a supervised learning algorithm commonly used for classification problems.

Although its name includes the term regression, it can be used to classify data into multiple categories.

In this project, Logistic Regression learns relationships between the engineered match features and the three possible match outcomes. It estimates class probabilities and selects the outcome with the highest predicted probability.

We used Logistic Regression as a relatively simple classification model to establish a baseline for comparison with the tree-based ensemble models.

Implementation settings:

- Maximum iterations: 2,000
- Random state: 42

### 3.5.2 Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce a prediction.

A decision tree makes predictions by splitting data according to feature values. Each split separates observations into smaller groups based on the characteristics of the input data.

Random Forest improves on an individual decision tree by training multiple trees and combining their predictions. This helps reduce the influence of individual tree errors and allows the model to capture more complex relationships.

Our implementation uses:

- Number of trees: 400
- Minimum samples per leaf: 2
- Class weighting: `balanced_subsample`
- Random state: 42

The class-weighting setting adjusts the influence of different classes during training to help address differences in class frequencies.

### 3.5.3 Extra Trees

Extra Trees, or Extremely Randomized Trees, is another tree-based ensemble learning algorithm.

Similar to Random Forest, it combines multiple decision trees. However, Extra Trees introduces additional randomness when selecting split thresholds within the trees.

This randomisation can help reduce correlation between individual trees and improve the model's ability to generalise.

Our implementation uses:

- Number of trees: 500
- Minimum samples per leaf: 2
- Class weighting: `balanced`
- Random state: 42

### 3.5.4 Dummy Classifier

A Dummy Classifier was included as a baseline model.

It uses a simple majority-class strategy, predicting the most frequent outcome in the training data rather than learning meaningful relationships between match features and outcomes.

This provides a reference point for determining whether the machine learning models perform better than a basic prediction strategy.

## 3.6 Training and Testing Strategy

To evaluate the models fairly, the dataset was divided chronologically rather than randomly.

This is particularly important for football prediction because future match results should not be used to predict earlier matches.

The 32,821 prediction samples from 1990 onwards were divided using an 80/20 chronological split.

| Dataset | Number of Matches | Period |
|---|---:|---|
| Training | 26,212 | Before 19 November 2019 |
| Testing | 6,609 | 19 November 2019 onwards |
| Total | 32,821 | 1990 onwards |

The models were trained using the earlier matches and evaluated on the later matches.

To prevent data leakage, all matches played on the same date use historical information from before that date. The results from those matches are only added to the historical statistics after their pre-match features have been generated.

During the test period, earlier test-match outcomes update the historical team statistics and Elo ratings for subsequent fixtures. However, the trained model weights remain fixed.

This simulates a sequential prediction setting in which results from completed matches become available before later matches are predicted.

---

# IV. Evaluation and Analysis

## 4.1 Exploratory Data Analysis

Exploratory Data Analysis (EDA) was conducted to understand the distribution of international football match results and identify potential factors that may influence match outcomes.

The following analysis focuses on matches from 1990 onwards, covering 32,821 matches.

### 4.1.1 Distribution of Match Outcomes

We first examined the distribution of international football match outcomes.

![Distribution of Match Outcomes](results/figures/outcome_distribution.png)

*Figure 1. Distribution of international football match outcomes.*

The dataset contained 32,821 matches, with the following results:

| Match Outcome | Percentage |
|---|---:|
| Home Win | 48.47% |
| Away Win | 28.08% |
| Draw | 23.45% |

Home wins were the most frequent outcome, followed by away wins and draws.

This suggests that home advantage may play an important role in international football and should be considered when developing predictive models.

### 4.1.2 Home Advantage and Venue

We compared match outcomes between neutral and non-neutral venues.

![Home Advantage](results/figures/home_advantage.png)

*Figure 2. Home win percentage across neutral and non-neutral venues.*

For non-neutral matches, home wins accounted for approximately 50.73% of outcomes, compared to 44.22% for neutral matches.

This indicates that teams may benefit from playing at their home venue. Consequently, home advantage and neutral-venue information were included as predictive features.

Historical percentages should nevertheless be interpreted with caution because the number of neutral-venue matches varied across different time periods.

### 4.1.3 Team Participation

We examined the national teams with the highest number of international match appearances.

![Top 10 Teams](results/figures/top_teams.png)

*Figure 3. National teams with the highest number of international match appearances.*

Mexico recorded the highest number of appearances (665), followed by the United States (627) and Saudi Arabia (585).

This highlights differences in international match participation across national teams and demonstrates the scale of historical information available for feature engineering.

### 4.1.4 Tournament Distribution

Tournament analysis showed that friendly matches were the most common individual category, with 10,758 matches.

![Tournament Distribution](results/figures/tournament_distribution.png)

*Figure 4. Distribution of the most common international football tournaments.*

World Cup qualification was the second most common category, with 6,977 matches.

When grouped into friendly and competitive fixtures, competitive matches accounted for 67.22% of the dataset, while friendlies accounted for 32.78%.

### 4.1.5 Friendly vs Competitive Matches

We examined the distribution of friendly and competitive international matches to understand the composition of the dataset.

For this analysis, matches recorded under the tournament category "Friendly" were classified as friendly matches, while all other tournament categories were grouped as competitive matches.

![Friendly vs Competitive Matches](results/figures/match_type_distribution.png)

*Figure 5. Proportion of friendly and competitive matches.*

The results showed that competitive matches accounted for 67.22% of the dataset, while friendly matches represented 32.78%.

This distinction may be relevant to match outcome prediction, as teams may approach friendly and competitive fixtures differently in terms of strategy, team selection and match intensity. Tournament type was therefore included as a categorical predictive feature.

### 4.1.6 Goal Scoring Patterns

Home teams scored an average of 1.65 goals per match, compared to 1.11 goals for away teams. The average combined goals per match was approximately 2.76.

![Goal Distribution](results/figures/goal_distribution.png)

*Figure 6. Distribution of total goals scored per international match.*

The distribution of total goals showed that matches with relatively few goals were much more common than high-scoring matches.

Overall, these exploratory findings identified several potentially useful factors for our prediction task, including home advantage, tournament type and historical team performance.

## 4.2 Model Evaluation Metrics

The models were evaluated using several classification metrics to provide a more complete understanding of their performance.

### Accuracy

Accuracy measures the proportion of all predictions that were correct.

It provides an overall indication of how often the model predicts the correct match outcome.

### Balanced Accuracy

Balanced accuracy calculates the average recall across all outcome classes.

Unlike ordinary accuracy, it gives equal importance to home wins, draws and away wins, making it useful when the outcome classes are not equally represented.

### Precision

Precision measures how many predictions assigned to a particular class were actually correct.

For example, home-win precision measures the proportion of predicted home wins that were actual home wins.

### Recall

Recall measures how many actual examples of a particular class were correctly identified by the model.

Draw recall is particularly important in this project because draws are more difficult for the models to identify.

### F1-Score and Macro-F1

The F1-score combines precision and recall into a single metric.

Macro-F1 calculates the average F1-score across all three outcome classes, giving each class equal importance regardless of how frequently it appears.

### Confusion Matrix

A confusion matrix compares actual outcomes against predicted outcomes.

It helps identify which classes the model predicts correctly and which outcomes are frequently misclassified.

## 4.3 Model Comparison

The following table compares the performance of the four models on the chronological test dataset containing 6,609 matches.

| Model | Accuracy | Balanced Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Dummy Classifier | 47.72% | 33.33% | 21.54% |
| Logistic Regression | **60.84%** | 50.92% | 46.48% |
| Random Forest | 59.90% | 51.05% | 48.03% |
| Extra Trees | 59.22% | **52.25%** | **50.87%** |

The results show that all three machine learning models performed better than the Dummy Classifier baseline across the reported metrics.

Logistic Regression achieved the highest accuracy at 60.84%, indicating that it correctly classified the largest proportion of test matches.

However, Extra Trees achieved the highest balanced accuracy of 52.25% and macro-F1 of 50.87%. This suggests that Extra Trees provided a more balanced performance across the three outcome classes.

Random Forest achieved an accuracy of 59.90% and macro-F1 of 48.03%, placing it between Logistic Regression and Extra Trees for these main evaluation metrics.

These results demonstrate that the model with the highest overall accuracy is not necessarily the model that performs best across all outcome classes.

## 4.4 Confusion Matrix Analysis

The confusion matrices provide further insight into the predictions made by each model.

The following matrices use the class order:

1. Home Win
2. Draw
3. Away Win

Rows represent actual outcomes, while columns represent predicted outcomes.

### Logistic Regression

| Actual / Predicted | Home Win | Draw | Away Win |
|---|---:|---:|---:|
| Home Win | 2,772 | 47 | 335 |
| Draw | 955 | 51 | 501 |
| Away Win | 706 | 44 | 1,198 |

Logistic Regression performed particularly well at identifying home wins, achieving a recall of 87.89%.

However, it struggled to identify draws, correctly predicting only 51 of the 1,507 actual draws. Its draw recall was 3.38%.

### Random Forest

| Actual / Predicted | Home Win | Draw | Away Win |
|---|---:|---:|---:|
| Home Win | 2,638 | 139 | 377 |
| Draw | 873 | 113 | 521 |
| Away Win | 610 | 130 | 1,208 |

Random Forest achieved a home-win recall of 83.64% and an away-win recall of 62.01%.

Its draw recall improved to 7.50%, although the model still misclassified many actual draws as home or away wins.

### Extra Trees

| Actual / Predicted | Home Win | Draw | Away Win |
|---|---:|---:|---:|
| Home Win | 2,436 | 299 | 419 |
| Draw | 719 | 242 | 546 |
| Away Win | 453 | 259 | 1,236 |

Extra Trees achieved the highest draw recall among the three machine learning models at 16.06%.

It also achieved the highest balanced accuracy and macro-F1, suggesting that its predictions were more evenly distributed across the outcome classes.

However, it still misclassified many actual draws, demonstrating that predicting draws remains a major challenge.

## 4.5 Discussion of Results

Several observations can be made from the model evaluation.

### 4.5.1 Logistic Regression Achieved the Highest Accuracy

Logistic Regression achieved the highest accuracy at 60.84%.

This indicates that a relatively simple classification model can perform competitively when provided with relevant historical team statistics and match-context features.

Its performance also demonstrates the importance of feature engineering in improving predictions.

### 4.5.2 Extra Trees Achieved the Best Balanced Performance

Although Extra Trees achieved slightly lower accuracy than Logistic Regression, it produced the highest balanced accuracy and macro-F1.

This suggests that Extra Trees was better at identifying different match outcomes, particularly draws, rather than focusing primarily on the most common class.

### 4.5.3 Draw Prediction Remains Difficult

All three models struggled to identify draws.

The actual test dataset contained 1,507 draws, but the models correctly identified only:

- Logistic Regression: 51 draws.
- Random Forest: 113 draws.
- Extra Trees: 242 draws.

This suggests that historical team statistics and match-context features alone may not fully capture the conditions that lead to a draw.

### 4.5.4 Importance of Evaluation Metrics

Comparing only accuracy would suggest that Logistic Regression was the best model.

However, balanced accuracy and macro-F1 show that Extra Trees performed better when considering all three outcome classes.

This demonstrates why multiple evaluation metrics are necessary for multi-class classification problems, especially when the target classes have different frequencies.

---

# V. Related Work

## 5.1 Existing Research and Concepts

Machine learning has been widely applied to classification and prediction problems involving historical data.

Our project uses several established machine learning approaches:

- **Logistic Regression:** A statistical classification method used to estimate the probability of categorical outcomes.
- **Decision Trees:** Tree-based models that make predictions through a sequence of feature-based decisions.
- **Random Forest:** An ensemble method that combines multiple decision trees to improve prediction performance.
- **Extra Trees:** An ensemble method that introduces additional randomness into decision-tree construction.

These methods provide different approaches to learning relationships between historical team performance, match conditions and match outcomes.

The project also applies feature engineering and chronological data splitting to ensure that the models use information that would realistically be available before each match.

## 5.2 AI/ML Concepts Applied from Course Materials

Several concepts introduced in the AI/ML lectures were applied in this project.

| Course Concept | Application in Our Project |
|---|---|
| Supervised Learning | Models learn from historical matches with known outcomes |
| Classification | Predicting home win, draw or away win |
| Feature Engineering | Creating team-form, historical-performance, head-to-head and Elo features |
| Data Preprocessing | Handling missing historical values, scaling numerical data and encoding categorical data |
| Decision Trees | Used as the underlying learning structure for Random Forest and Extra Trees |
| Ensemble Learning | Combining predictions from multiple decision trees |
| Model Training and Testing | Separating earlier matches from later matches using a chronological split |
| Model Evaluation | Measuring performance using accuracy, precision, recall, F1-score and confusion matrices |

The lecture materials also introduced concepts such as entropy and information gain for understanding how decision trees select splits. These concepts provide theoretical background for tree-based learning, although our implementation relies on Scikit-learn's built-in tree algorithms rather than manually implementing the splitting process.

Similarly, the lectures introduced loss functions and gradient descent as optimisation concepts. In our implementation, Scikit-learn handles the model-fitting and optimisation procedures. We did not implement gradient descent manually.

## 5.3 Tools and Libraries

The following tools and libraries were used throughout the project:

| Tool / Library | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation, cleaning and preprocessing |
| NumPy | Numerical operations and data processing |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Scikit-learn | Preprocessing, machine learning model implementation and evaluation |
| Jupyter Notebook | Interactive data exploration and experimentation |
| GitHub | Project documentation, version control and collaboration |

---

# VI. Conclusion and Discussion

## 6.1 Conclusion

This project investigated the application of supervised machine learning techniques to international football match outcome prediction.

Using the International Football Results dataset, we explored historical match patterns, engineered predictive features and developed three classification models: Logistic Regression, Random Forest and Extra Trees.

The models were evaluated using a chronological test dataset containing 6,609 matches.

Among the three models, Logistic Regression achieved the highest accuracy of 60.84%. However, Extra Trees achieved the highest balanced accuracy of 52.25% and macro-F1 of 50.87%, indicating better performance across the three outcome classes.

The results also showed that predicting draws remains challenging for all three models. This highlights the uncertainty involved in football match prediction and the limitations of relying solely on historical team performance and match-context information.

Overall, the project demonstrates how feature engineering, supervised learning and model evaluation can be applied to historical sports data to identify patterns and make predictions.

## 6.2 Limitations

Despite achieving better results than the baseline model, several limitations remain.

- **Limited Match Information:** The dataset mainly contains historical match results and basic match information. It does not include detailed player statistics, injuries, suspensions or team lineups.
- **Changing Team Strength:** National team performance changes over time due to differences in players, managers, tactics and team development.
- **Draw Prediction:** The models struggle to identify draws, suggesting that the current features may not sufficiently capture the factors contributing to drawn matches.
- **Historical Data Limitations:** Historical results may not always accurately represent a team's current strength.
- **Exploratory Evaluation:** The chronological test results provide an initial benchmark. The EDA examined the full historical period before the split, so the test set should not be interpreted as a completely untouched final evaluation.

In addition, the dataset's recorded scores include extra time but exclude penalty shootouts. Therefore, the target represents the recorded match result including extra time, rather than strictly the result after 90 minutes.

## 6.3 Future Improvements

Potential future improvements include:

- Incorporating player-level information, injuries and team lineups.
- Including external team-strength indicators and more detailed performance statistics.
- Improving draw prediction through additional features and alternative classification strategies.
- Exploring additional machine learning algorithms.
- Conducting further chronological validation and testing on a completely unseen future period.
- Investigating additional feature-engineering techniques to capture changes in team performance over time.

---

# References

1. Jürisoo, M. (n.d.). *International Football Results Dataset*. Kaggle. https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017

2. Scikit-learn Developers. (n.d.). *Scikit-learn: Machine Learning in Python*. https://scikit-learn.org/stable/

3. Scikit-learn Developers. (n.d.). *Logistic Regression*. https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression

4. Scikit-learn Developers. (n.d.). *Ensemble Methods: Random Forests and Extra Trees*. https://scikit-learn.org/stable/modules/ensemble.html

5. Pandas Development Team. (n.d.). *Pandas Documentation*. https://pandas.pydata.org/docs/

6. Breiman, L. (2001). Random Forests. *Machine Learning, 45*, 5–32. https://doi.org/10.1023/A:1010933404324

7. Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning, 63*, 3–42. https://doi.org/10.1007/s10994-006-6226-1

8. AI/ML course lecture materials provided for the project, covering supervised learning, decision trees, ensemble learning, optimisation and model evaluation.
