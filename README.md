# Projekt Zaliczeniowy: Detekcja Spamu (SMS Spam Collection)
Autorzy:
Andrii Hoba
Jakub Zielski

## 1. Opis Projektu
Celem projektu jest stworzenie aplikacji wykorzystującej uczenie maszynowe (Machine Learning) oraz przetwarzanie języka naturalnego (NLP) do automatycznej klasyfikacji wiadomości SMS na dwie kategorie:
- **Ham** (wiadomości normalne)
- **Spam** (wiadomości niechciane)

Projekt został zrealizowany w języku **Python** z zachowaniem zasad programowania obiektowego (**OOP**) oraz dobrych praktyk inżynierii oprogramowania (testy jednostkowe, kontrola wersji).

---

## 2. Realizacja Wymagań

Projekt spełnia wszystkie punkty wymagane w zadaniu zaliczeniowym:

### 1. Pobieranie danych
Zaimplementowano klasę `DataLoader`, która automatycznie pobiera archiwum ZIP ze zbioru **UCI Machine Learning Repository**, rozpakowuje je i wczytuje do ramki danych (Pandas DataFrame).

### 2. Przetwarzanie danych (NLP)
Klasa `DataPreprocessor` realizuje potok czyszczenia tekstu:
- **Normalizacja:** zamiana liter na małe.
- **Filtrowanie:** usuwanie znaków specjalnych, cyfr oraz interpunkcji.
- **Stop Words:** usuwanie słów niesemantycznych (np. "the", "is", "in") z biblioteki NLTK.
- **Stemming:** sprowadzanie słów do ich rdzenia (algorytm PorterStemmer).

### 3. Analiza Danych (EDA)
Klasa `DataVisualizer` generuje wykresy pozwalające zrozumieć strukturę danych:
- Rozkład klas (niezbalansowany zbiór: przewaga wiadomości "ham").
- Histogram długości wiadomości (wiadomości "spam" są średnio dłuższe).
- Macierz korelacji cech numerycznych.

### 4. Modelowanie i Wektoryzacja
- Zastosowano wektoryzację **TF-IDF** (Term Frequency-Inverse Document Frequency) z ograniczeniem do 3000 cech.
- Wytrenowano dwa alternatywne modele w celu porównania wyników:
    1.  **Naive Bayes (MultinomialNB)**
    2.  **Support Vector Machine (SVM, kernel liniowy)**

### 5. Testy
Projekt zawiera testy jednostkowe (`tests/test_project.py`) oparte na bibliotece `unittest`, które weryfikują poprawność czyszczenia tekstu oraz inicjalizację modeli.

---

## 3. Wyniki i Ewaluacja

Do oceny jakości modeli wykorzystano metrykę **Accuracy** (dokładność) oraz **Confusion Matrix** (macierz pomyłek).

### Wyniki eksperymentu:

| Model | Accuracy (Dokładność) | Wnioski |
|-------|-----------------------|---------|
| **Naive Bayes** | **97.94%** | Bardzo szybki trening, wysoka skuteczność, ale minimalnie gorszy od SVM. |
| **SVM (Linear)** | **98.83%** | **Najlepszy wynik.** Doskonale radzi sobie z liniową separacją danych tekstowych. |

### Raport klasyfikacji dla najlepszego modelu (SVM):
```text
              precision    recall  f1-score   support

           0       0.99      1.00      0.99       966
           1       0.99      0.92      0.95       149

    accuracy                           0.99      1115
   macro avg       0.99      0.96      0.97      1115
weighted avg       0.99      0.99      0.99      1115