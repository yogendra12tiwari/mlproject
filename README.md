## End to end Machine Learning PROJECT 
# Student Performance Prediction

An end-to-end Machine Learning application that predicts students' math scores using demographic information and reading/writing scores.

## Architecture

```mermaid
flowchart TD
    A[Student Dataset] --> B[Data Ingestion]
    B --> C[Data Transformation]
    C --> D[Model Training & Tuning]
    D --> E[Trained Model & Preprocessor]
    E --> F[Flask Web Application]
    F --> G[Prediction Output]

    F --> H[Docker]
    H --> I[Docker Hub]

    F --> J[AWS Elastic Beanstalk]
    K[GitHub] --> L[AWS CodePipeline]
    L --> J
```

## Tech Stack

- **Language:** Python
- **ML:** Scikit-learn, Pandas, NumPy
- **Backend:** Flask
- **Containerization:** Docker
- **Image Registry:** Docker Hub
- **Cloud Deployment:** AWS Elastic Beanstalk
- **CI/CD:** GitHub, AWS CodePipeline

## Machine Learning Workflow

1. Data ingestion and train-test splitting.
2. Data preprocessing and feature transformation.
3. Training multiple regression algorithms.
4. Hyperparameter tuning and model comparison.
5. Saving the best model and preprocessor.
6. Integrating predictions with Flask.

## Model Performance

- Best Model: Linear Regression
- Test R² Score: **0.88**

## Run Locally

```bash
git clone https://github.com/yogendra12tiwari
cd mlproject

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
python application.py
```

Open `http://127.0.0.1:5000` in your browser.

## Project Links

- **Live Application:** http://studentperformance-env2.eba-33gnt2tw.eu-north-1.elasticbeanstalk.com/predictdata
- **Docker Hub:** https://hub.docker.com/repository/docker/yogendra12tiwari/student-performance/
- **Source Code:** https://github.com/yogendra12tiwari/mlproject

---

Built to explore the complete journey from Machine Learning development to cloud deployment.
