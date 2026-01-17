# tests/test_project.py

import unittest
import pandas as pd
from src.preprocessor import DataPreprocessor
from src.model import SpamModel


class TestSpamProject(unittest.TestCase):
    """
    Klasa testująca kluczowe funkcjonalności projektu.
    Realizuje wymaganie: Testy jednostkowe.
    """

    def setUp(self):
        """
        Metoda uruchamiana przed każdym testem.
        Przygotowuje instancje klas.
        """
        self.preprocessor = DataPreprocessor()
        self.model_trainer = SpamModel()

    def test_text_cleaning_special_chars(self):
        """
        Test sprawdza, czy usuwane są znaki specjalne i liczby.
        """
        raw_text = "Hello!!! 123 World..."
        cleaned = self.preprocessor.clean_text(raw_text)

        # Sprawdzamy, czy nie ma wykrzykników ani cyfr
        self.assertFalse('!' in cleaned)
        self.assertFalse('1' in cleaned)
        # Sprawdzamy czy tekst jest małymi literami
        self.assertTrue(cleaned.islower())

    def test_text_cleaning_stopwords_and_stemming(self):
        """
        Test sprawdza usuwanie 'stop words' (np. 'is', 'the')
        oraz stemming (sprowadzanie do rdzenia, np. running -> run).
        """
        raw_text = "The boy is running"
        cleaned = self.preprocessor.clean_text(raw_text)

        # 'The' i 'is' powinny zostać usunięte
        self.assertNotIn('the', cleaned)
        self.assertNotIn('is', cleaned)

        # 'running' powinno zostać zamienione na 'run' (PorterStemmer)
        self.assertIn('run', cleaned)

    def test_model_initialization(self):
        """
        Test sprawdza, czy modele są poprawnie zainicjowane.
        """
        models = self.model_trainer.models
        self.assertIn("Naive Bayes", models)
        self.assertIn("SVM (Support Vector Machine)", models)

    def test_vectorizer_configuration(self):
        """
        Test sprawdza, czy wektoryzator ma poprawne parametry.
        """
        # Sprawdzamy, czy limit słów to 3000 (tak jak ustawiliśmy w kodzie)
        self.assertEqual(self.model_trainer.vectorizer.max_features, 3000)


if __name__ == '__main__':
    unittest.main()