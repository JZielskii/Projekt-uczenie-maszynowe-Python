# src/preprocessor.py

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


class DataPreprocessor:
    """
    Klasa odpowiedzialna za przetwarzanie wstępne danych tekstowych.
    Realizuje wymaganie: Przeprocesowanie danych (normalizacja, filtrowanie).
    """

    def __init__(self):
        """
        Inicjalizacja preprocesora. Pobiera niezbędne zasoby NLTK.
        """
        # Pobieranie listy "stop words" (słowa typu "the", "a", "in", które nie niosą treści)
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')

        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()

    def clean_text(self, text: str) -> str:
        """
        Funkcja czyszcząca pojedynczy tekst:
        1. Usuwa znaki specjalne i liczby.
        2. Zamienia na małe litery.
        3. Usuwa 'stop words'.
        4. Stosuje stemming (sprowadza słowa do ich rdzenia).

        :param text: Surowy tekst wiadomości.
        :return: Oczyszczony tekst.
        """
        # 1. Usuwanie wszystkiego co nie jest literą (zostają tylko a-z, A-Z)
        text = re.sub(r'[^a-zA-Z]', ' ', text)

        # 2. Zamiana na małe litery
        text = text.lower()

        # 3. Tokenizacja (rozbicie na słowa)
        words = text.split()

        # 4. Usuwanie stop words i stemming
        # (np. "running" -> "run", "to" -> usunięte)
        cleaned_words = [self.stemmer.stem(word) for word in words if word not in self.stop_words]

        return ' '.join(cleaned_words)

    def preprocess_dataframe(self, df: pd.DataFrame, text_column: str, label_column: str) -> pd.DataFrame:
        """
        Przetwarza całą ramkę danych (DataFrame).
        1. Koduje etykiety (ham=0, spam=1).
        2. Czyści tekst wiadomości.
        3. Dodaje kolumnę z długością wiadomości (do analizy).

        :param df: Pandas DataFrame.
        :param text_column: Nazwa kolumny z tekstem.
        :param label_column: Nazwa kolumny z etykietą.
        :return: Przetworzony DataFrame.
        """
        df_clean = df.copy()

        print("[INFO] Rozpoczynam czyszczenie tekstu...")
        # Zastosowanie funkcji clean_text dla każdego wiersza
        df_clean['cleaned_text'] = df_clean[text_column].apply(self.clean_text)

        # Kodowanie etykiet: ham -> 0, spam -> 1
        print("[INFO] Kodowanie etykiet (ham=0, spam=1)...")
        df_clean['target'] = df_clean[label_column].map({'ham': 0, 'spam': 1})

        # Dodanie długości wiadomości (przydatne do analizy)
        df_clean['length'] = df_clean[text_column].apply(len)

        print("[SUKCES] Przetwarzanie danych zakończone.")
        return df_clean