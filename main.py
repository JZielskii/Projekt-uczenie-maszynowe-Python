# main.py

from src.data_loader import DataLoader
from src.preprocessor import DataPreprocessor
# from src.visualizer import DataVisualizer # wykresy
from src.model import SpamModel


def main():
    # --- KROK 1: Pobieranie danych ---
    print(">>> KROK 1: POBIERANIE DANYCH")
    DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    loader = DataLoader(DATA_URL)
    df = loader.load_data()

    if df.empty: return

    # --- KROK 2: Preprocessing ---
    print("\n>>> KROK 2: CZYSZCZENIE DANYCH")
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.preprocess_dataframe(df, text_column='message', label_column='label')

    # --- KROK 3: Trenowanie i Ocena ---
    print("\n>>> KROK 3: MODELOWANIE I OCENA")
    model_trainer = SpamModel()

    # Przygotowanie danych (Wektoryzacja)
    # Ważne: używamy kolumny 'cleaned_text' (tekst po preprocessingu) i 'target' (0/1)
    X_train, X_test, y_train, y_test = model_trainer.prepare_data(df_clean, text_col='cleaned_text', label_col='target')

    # Trenowanie i wyświetlanie wyników dla obu modeli
    results = model_trainer.train_and_evaluate(X_train, X_test, y_train, y_test)

    print("\n>>> PODSUMOWANIE WYNIKÓW (ACCURACY):")
    for name, acc in results.items():
        print(f"Model: {name} | Accuracy: {acc:.2%}")


if __name__ == "__main__":
    main()