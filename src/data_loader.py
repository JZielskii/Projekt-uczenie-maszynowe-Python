# src/data_loader.py

import os
import requests
import zipfile
import io
import pandas as pd


class DataLoader:
    """
    Klasa odpowiedzialna za pobieranie i ładowanie danych.
    Realizuje wymaganie: Pobieranie danych ze strony internetowej.
    """

    def __init__(self, url: str, save_path: str = 'data'):
        """
        Inicjalizacja dataloadera.

        :param url: Adres URL do pliku zip z danymi (UCI Repository).
        :param save_path: Folder, w którym zostaną zapisane dane.
        """
        self.url = url
        self.save_path = save_path
        self.file_name = "SMSSpamCollection"  # Nazwa pliku wewnątrz archiwum UCI

        # Tworzenie folderu na dane, jeśli nie istnieje
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)

    def download_and_extract(self):
        """
        Pobiera archiwum ZIP z URL i rozpakowuje je.
        """
        print(f"[INFO] Pobieranie danych z: {self.url}")
        try:
            response = requests.get(self.url)
            response.raise_for_status()  # Sprawdzenie czy nie ma błędu HTTP

            # Użycie io.BytesIO do obsługi pliku w pamięci
            with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                z.extractall(self.save_path)
                print(f"[SUKCES] Dane zostały pobrane i rozpakowane do folderu '{self.save_path}'.")
        except Exception as e:
            print(f"[BŁĄD] Wystąpił problem podczas pobierania danych: {e}")

    def load_data(self) -> pd.DataFrame:
        """
        Wczytuje surowe dane do obiektu DataFrame.

        :return: pandas DataFrame z kolumnami 'label' i 'message'.
        """
        file_path = os.path.join(self.save_path, self.file_name)

        if not os.path.exists(file_path):
            print(f"[OSTRZEŻENIE] Plik {file_path} nie istnieje. Próba pobrania...")
            self.download_and_extract()

        try:
            # Format danych UCI to TSV (Tab Separated Values) bez nagłówka
            df = pd.read_csv(file_path, sep='\t', header=None, names=['label', 'message'])
            print(f"[INFO] Dane załadowane. Liczba wierszy: {len(df)}")
            return df
        except Exception as e:
            print(f"[BŁĄD] Nie udało się wczytać pliku CSV: {e}")
            return pd.DataFrame()


# Przykład użycia (tylko do testów, normalnie uruchamiane z main.py):
if __name__ == "__main__":
    url_uci = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    loader = DataLoader(url_uci)
    df = loader.load_data()
    print(df.head())