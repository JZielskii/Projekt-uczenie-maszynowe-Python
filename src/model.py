# src/model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt


class SpamModel:
    """
    Klasa odpowiedzialna za uczenie maszynowe.
    Realizuje wymagania: Wektoryzacja, Trenowanie modelu, Alternatywne klasyfikatory.
    """

    def __init__(self):
        """
        Inicjalizacja.
        vectorizer: TfidfVectorizer zamienia słowa na liczby (macierz TF-IDF).
        models: Słownik z modelami do przetestowania (Naive Bayes i SVM).
        """
        # Używamy max_features=3000, aby ograniczyć liczbę słów do 3000 najważniejszych
        self.vectorizer = TfidfVectorizer(max_features=3000)
        self.models = {
            "Naive Bayes": MultinomialNB(),
            "SVM (Support Vector Machine)": SVC(kernel='linear', random_state=42)
        }
        self.trained_models = {}

    def prepare_data(self, df: pd.DataFrame, text_col: str, label_col: str):
        """
        Dzieli dane na zbiór treningowy i testowy oraz wektoryzuje tekst.
        """
        X = df[text_col]
        y = df[label_col]

        # Podział na zbiór treningowy (80%) i testowy (20%)
        print("[INFO] Podział danych na train/test...")
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Wektoryzacja (uczymy wektoryzer TYLKO na danych treningowych, by uniknąć wycieku danych!)
        print("[INFO] Wektoryzacja tekstu (TF-IDF)...")
        X_train_vec = self.vectorizer.fit_transform(X_train_raw)
        X_test_vec = self.vectorizer.transform(X_test_raw)

        return X_train_vec, X_test_vec, y_train, y_test

    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        """
        Trenuje zdefiniowane modele i wyświetla wyniki.
        """
        results = {}

        for name, model in self.models.items():
            print(f"\n--- Trenowanie modelu: {name} ---")
            model.fit(X_train, y_train)
            self.trained_models[name] = model

            # Przewidywanie na zbiorze testowym
            y_pred = model.predict(X_test)

            # Ocena
            acc = accuracy_score(y_test, y_pred)
            results[name] = acc
            print(f"[WYNIK] Dokładność (Accuracy): {acc:.4f}")
            print("Raport klasyfikacji:")
            print(classification_report(y_test, y_pred))

            # Wizualizacja Macierzy Pomyłek (Confusion Matrix)
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title(f'Confusion Matrix - {name}')
            plt.xlabel('Przewidziana klasa')
            plt.ylabel('Prawdziwa klasa')
            plt.tight_layout()
            plt.show()

        return results