# HumanOS Intelligence

### Understanding how I work, rest and procrastinate.

**A Personal Data Science, Statistics & Machine Learning Project**

HumanOS Intelligence started with something simple: tracking my own daily life.

I wanted to understand my routines better, particularly how my mood, energy, sleep, stress and other everyday behaviours relate to my academic productivity.

Rather than working with a publicly available dataset, I decided to investigate something much closer to home: my own daily tracking data.

What started as personal tracking gradually developed into a data science project combining statistical analysis, machine learning, data visualisation and web development.

The idea is simple take the data I collected about myself and investigate what it can actually tell me.

---

## The Research Question

**To what extent are daily behavioural and wellbeing indicators associated with perceived academic productivity and deep work quality?**

The project investigates potential relationships between everyday behavioural and wellbeing indicators and two subjective outcomes: perceived academic productivity and deep work quality.

Variables explored include:

- Mood and energy levels
- Sleep duration
- Stress levels
- Exercise
- Social interactions
- Meal quality
- Perceived productivity
- Deep-work quality

The original dataset represents one individual's daily tracking observations, not a sample of multiple participants.

---

## Project Objectives

The main objectives were to:

- Audit, clean and prepare personally collected data.
- Explore patterns in daily behaviours and wellbeing indicators.
- Investigate associations between behavioural factors and perceived productivity.
- Apply statistical methods to examine relationships and test hypotheses.
- Develop and evaluate machine learning models.
- Build an interactive dashboard to communicate the analytical work.

---

## Technical Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Statistical analysis | SciPy, Statsmodels, Scikit-posthocs |
| Machine learning | Scikit-learn |
| Visualisation | Matplotlib, Plotly |
| Web development | Flask, HTML, CSS |
| Development assistance | Claude AI |

---

## Project Workflow

### 01. Data Auditing and Preparation

The project begins with an audit of the collected dataset.

This includes examining data types, missing values, duplicate records, variable consistency and the overall structure of the observations.

The cleaning process prepares the data for subsequent statistical analysis.

### 02. Exploratory Data Analysis

Exploratory analysis investigates the distribution and behaviour of the recorded variables.

Visualisations and descriptive statistics are used to examine patterns involving mood, energy, stress, sleep, exercise and productivity.

### 03. Statistical Analysis

The statistical component moves beyond visual exploration to investigate relationships and evaluate evidence.

Methods include:

- Descriptive statistics
- Spearman rank correlation
- Hypothesis testing
- Group comparisons
- Multiple-comparison adjustments
- Regression modelling
- HC3 heteroskedasticity-robust standard errors
- Regression diagnostics
- Sensitivity analysis
- Temporal analysis

### 04. Machine Learning

Machine learning was explored to investigate whether behavioural and wellbeing indicators could help predict perceived productivity.

The process includes model development, cross-validation and performance evaluation.

Predictive performance is interpreted critically, particularly given the limited size and personal nature of the dataset.

### 05. Interactive Dashboard

A Flask application brings the analytical work together through an interactive web interface.

The dashboard contains five main sections:

| Section | Purpose |
|---|---|
| Dashboard | Overview of the project and key indicators |
| Data Exploration | Explore recorded variables and distributions |
| Statistical Analysis | Examine statistical findings and relationships |
| Machine Learning | Explore predictive modelling results |
| About | Project background, methodology and limitations |

---

## Public Demo and Data Privacy

The original dataset contains personal daily tracking information and is therefore not included in this public repository.

Instead, the public dashboard uses a **synthetic demonstration dataset** containing fictional observations.

This allows visitors to run and explore the application without accessing the original personal records.

A few important distinctions:

- The synthetic dataset is generated for demonstration purposes.
- Its observations do not represent my actual daily experiences.
- Demo dashboard outputs must not be interpreted as findings from the original research.
- The original dataset remains separate from the public repository.

The application defaults to the synthetic demonstration dataset, even if a local personal file exists. For local, private use only, set `HUMANOS_DATA_MODE=personal` and place the file at `data/processed/humanos_cleaned.csv`. The app fails to start if that file is missing. Never enable personal mode on a public deployment. Bundled model results are synthetic and are hidden in personal mode.

---

## Getting Started

### Requirements

- Python 3
- pip

### 1. Clone the repository

```bash
git clone https://github.com/neowasfound/HUMAN-OS-Personal-behavioral-data-science-project.git
cd HUMAN-OS-Personal-behavioral-data-science-project
```

### 2. Create a virtual environment

```bash
py -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
py -m pip install -r requirements.txt
```

### 5. Run the application

```bash
py app.py
```

To opt into personal data locally in PowerShell, set `$env:HUMANOS_DATA_MODE = 'personal'` before starting the app. Remove the variable to return to the demo.

### 6. Open the dashboard

Visit:

```text
http://127.0.0.1:5000
```

The application should automatically load the synthetic demonstration dataset included in `demo_data/`.

---

## Repository Structure

```text
HumanOS-Intelligence/
│
├── 01_data_audit.py
├── 02_cleaning.py
├── ...
├── 26_machine_visualisation.py
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── demo_data/
│   ├── generate_demo_data.py
│   └── humanos_demo.csv
│
├── static/
│   ├── css/
│   │   └── style.css
│   └── images/
│       └── logo-meme.jpg
│
└── templates/
    ├── index.html
    ├── analysis.html
    ├── statistics.html
    ├── machine_learning.html
    └── about.html
```

The numbered Python scripts document the progression of the original data analysis workflow.

**Note:** The original analysis scripts require the corresponding private dataset at `data/processed/humanos_cleaned.csv`. That dataset is not included in this repository. The synthetic demo dataset is intended for the Flask dashboard, not as a replacement for the original research data.

---

## Limitations and Considerations

The project has several important limitations:

- **Single-person dataset:** The observations represent one individual and cannot automatically be generalised to other people.
- **Subjective measurements:** Productivity and deep-work scores are self-assessments rather than objective performance measurements.
- **Observational data:** Identified associations do not establish causal relationships.
- **Tracking gaps:** Missing periods reflect interruptions in the tracking habit, not necessarily inactivity.
- **Potential confounding factors:** Academic workload, deadlines and other external circumstances may influence the observed relationships.
- **Limited sample size:** The available observations restrict the complexity and generalisability of statistical and predictive models.

These limitations are considered when interpreting the analytical results.

---

## What I Took Away From This

One of the things I enjoyed most about this project was connecting concepts from Computer Science and Statistics to something I experience every day.

I worked through the process of collecting and preparing data, exploring patterns, investigating relationships, developing statistical models and building an application to present the work.

It also taught me that data doesn't always tell the story you expect. Sometimes the interesting part isn't finding a strong relationship, but understanding why it might exist, what could influence it and what the data cannot tell you.

HumanOS Intelligence is essentially my attempt to turn personal tracking into a data science investigation.

---

**Project:** HumanOS Intelligence  
**Focus:** Personal Data Science, Behavioural Analytics, Statistics and Machine Learning  
**Built with:** Python, Flask, Pandas, Scikit-learn and Statsmodels

*The original research observations originate from my own personal daily tracking. The publicly available demonstration data is synthetic.*

\n