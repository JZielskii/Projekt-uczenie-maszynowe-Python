# src/visualizer.py

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


class DataVisualizer:
    """
    Klasa odpowiedzialna za wizualizację i analizę danych.
    Realizuje wymaganie: Wstępna analiza danych (statystyki, wykresy).
    """

    @staticmethod
    def plot_class_distribution(df: pd.DataFrame, target_column: str = 'label'):
        """
        Rysuje wykres słupkowy liczności klas (ham vs spam).
        """
        plt.figure(figsize=(6, 4))
        sns.countplot(x=target_column, data=df)
        plt.title('Rozkład klas (Ham vs Spam)')
        plt.xlabel('Klasa')
        plt.ylabel('Liczba wiadomości')
        plt.show()

    @staticmethod
    def plot_message_length(df: pd.DataFrame, length_column: str = 'length', target_column: str = 'label'):
        """
        Rysuje histogram długości wiadomości z podziałem na ham i spam.
        Pozwala zobaczyć, czy spam jest zazwyczaj dłuższy czy krótszy.
        """
        plt.figure(figsize=(10, 6))

        # Histogram dla Ham
        sns.histplot(df[df[target_column] == 'ham'][length_column], bins=50, alpha=0.5, label='Ham', color='blue')
        # Histogram dla Spam
        sns.histplot(df[df[target_column] == 'spam'][length_column], bins=50, alpha=0.5, label='Spam', color='red')

        plt.title('Rozkład długości wiadomości')
        plt.xlabel('Długość wiadomości (liczba znaków)')
        plt.ylabel('Liczba wiadomości')
        plt.legend()
        plt.show()

    @staticmethod
    def show_correlation(df: pd.DataFrame):
        """
        Wyświetla macierz korelacji dla danych numerycznych.
        """
        plt.figure(figsize=(6, 5))
        numeric_df = df.select_dtypes(include=['number'])
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
        plt.title('Macierz korelacji')
        plt.show()