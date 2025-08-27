Comment Toxicity Detection with Deep Learning & Streamlit

📌 Project Overview

This project implements a deep learning-based Natural Language Processing (NLP) model to detect toxic comments in real time. It classifies user comments into six categories:

Toxic

Severe Toxic

Obscene

Threat

Insult

Identity Hate

The model is deployed as an interactive Streamlit web application, enabling users to analyze individual comments or batch inputs and view prediction probabilities with visualization support.

Dataset:- https://drive.google.com/drive/folders/1WXLTp57_TYa61rcPfQIzRUcE1Rz76Emk?usp=sharing

🚀 Project Outcome

A deployable ML solution that provides real-time comment toxicity detection.
It can be integrated into:

Social media platforms for automated moderation

Online forums & news websites to filter user comments

E-learning portals to ensure safe environments

Brand monitoring tools for reputation management

🔑 Features

End-to-end NLP pipeline: Data preprocessing → Model training → Deployment

Bidirectional LSTM model for multi-label classification

Streamlit app for real-time predictions

Keyword-based detection as an additional safety layer

Visualizations: prediction probabilities via bar charts

🛠️ Tech Stack

Python

TensorFlow / Keras

Pandas, NumPy

Matplotlib, Seaborn, WordCloud

Streamlit

📂 Project Structure
├── Comment_Toxicity.ipynb   # Jupyter Notebook (EDA, preprocessing, model training)
├── Web.py                   # Streamlit app for deployment
├── tokenizer.pkl            # Saved tokenizer
├── toxic_model.h5           # Trained deep learning model
├── train.csv                # Training dataset
├── test.csv                 # Test dataset (optional, if used)
└── README.md                # Project documentation

⚙️ Installation & Usage

Clone the repository

git clone https://github.com/your-username/comment-toxicity-detection.git
cd comment-toxicity-detection


Install dependencies

pip install -r requirements.txt


Run the Streamlit app

streamlit run Web.py


Enter a comment in the UI and get real-time toxicity predictions.

📊 Exploratory Data Analysis (EDA)

Label distribution → Shows class imbalance

Multi-label distribution → Confirms multi-label nature of problem

Word clouds → Visualize frequent abusive vs neutral words

Comment length distribution → Guides sequence padding

📈 Model Performance

Strong performance on frequent categories (toxic, obscene, insult)

Lower performance on rare labels (threat, identity hate) due to class imbalance

Evaluation metrics: Precision, Recall, F1-score

💡 Future Improvements

Incorporate Transformer-based models (BERT, RoBERTa) for higher accuracy

Apply data augmentation for rare labels

Build API service for broader integration

👤 Contribution

Contribution: Individual Project

📜 License

This project is open-source and available under the MIT License.