# 🛡️ Dual-Cloud InsurTech AI System

Zaawansowany system wsparcia decyzji dla branży ubezpieczeniowej (InsurTech). Projekt łączy rozpoznawanie obrazu (Computer Vision) do oceny szkód komunikacyjnych oraz głębokie sieci neuronowe do oceny ryzyka klienta na podstawie danych historycznych i demograficznych.

## 🚀 Architektura i Wykorzystane Technologie

System został zaprojektowany z myślą o architekturze rozproszonej (Dual-Cloud), integrując dwa niezależne modele pod jednym, spójnym interfejsem użytkownika.

* **Moduł Wizyjny:** `TensorFlow` / `Keras`
* **Moduł Ryzyka:** `PyTorch` 
* **Przetwarzanie Danych:** `Pandas`, `NumPy`, `Scikit-Learn` 
* **Interfejs Użytkownika:** `Streamlit`

## 🧠 Główne Funkcjonalności (Wyzwania Inżynieryjne)

1. **Ocena Uszkodzeń (Image Classification):** Model klasyfikuje powagę uszkodzenia auta (Minor, Moderate, Severe). Wytrenowany przy użyciu potoków `tf.data`, wzmocniony przez *Data Augmentation* oraz *Fine-Tuning* odmrożonych warstw bazowych.
2. **Ocena Ryzyka (Tabular Data):** Model oceniający prawdopodobieństwo wystąpienia roszczenia (Claim Status). Zastosowano optymalizację pod zbiory niezbalansowane (`BCEWithLogitsLoss`) oraz inżynierię cech (ekstrakcja wartości liczbowych z tekstów operacyjnych silnika).
3. **Template-based Data Imputation:** Interfejs pozwala na wprowadzanie danych nowego klienta w czasie rzeczywistym. System automatycznie mapuje i imputuje podstawowe dane wpisane przez użytkownika na wymagany przez sieć wektor 83 zakodowanych parametrów (One-Hot Alignment).
