# Zadanie Oceny Neuromotorycznej - Rysowanie Spirali

## Opis
Ten eksperyment realizuje zadanie rysowania spirali do oceny neuromotorycznej (np. w badaniach nad chorobą Parkinsona) z użyciem tabletu Wacom.

## Wymagania
- **Sprzęt**: Wacom Intuos S (lub kompatybilny tablet) podłączony do macOS.
- **Oprogramowanie**: Standalone PsychoPy (zalecana wersja v2023.2+).

## Instalacja i konfiguracja
**Nie używaj `pip install`** z systemowym Pythonem (np. Python 3.13). Zależności tego projektu (np. `psychopy`, `wxPython`) są złożone i dostarczane razem z aplikacją Standalone PsychoPy.

1. **Zainstaluj PsychoPy**: Pobierz i zainstaluj aplikację Standalone PsychoPy dla macOS.
2. **Sprawdź sterowniki Wacom**: Upewnij się, że sterowniki Wacom są zainstalowane, a tablet działa jako urządzenie wskazujące.

## Jak uruchomić
1. Otwórz aplikację **PsychoPy**.
2. Przełącz się na widok **Coder** (jeśli otwiera się Builder, naciśnij `Cmd+L` lub wybierz View > Coder).
3. Kliknij `File` > `Open...` i wybierz `experiment.py` z tego folderu.
4. Kliknij przycisk **Run** (zielona ikonka biegnącej postaci) albo naciśnij `Cmd+R`.

## Wyniki
Dane są zapisywane w folderze `data/`:
- `results.csv`: Główna tabela (jeden wiersz na zakończoną próbę, pierwsza kolumna to `SubjectID`).
- `*_raw.csv`: Opcjonalny eksport diagnostyczny (domyślnie wyłączony w trybie `results_only`).

### Kolumny `results.csv` (aktualnie)
- `SubjectID`, `Trial`, `Timestamp`
- Kinematyka: `TotalTime_s`, `PathLength_units`, `MeanVelocity_units_s`, `MeanAcceleration_units_s2`, `NIV`, `SurfaceTime_s`, `AirTime_s`
- Precyzja: `RMSE_units`, `BoundaryCrossings`
- Segmentacja ruchu rysika: `StrokeCount`, `PenLiftCount`
- Jakość sygnału tabletu: `MeanPressure`, `PressureVariability`, `HasRealPressure`
- Próbkowanie: `TotalSamples`, `DrawingSamples`, `HoveringSamples`

## Szczegółowy słownik zmiennych (`results.csv`)

### Kolumny identyfikacyjne
- `SubjectID`: ID uczestnika wprowadzone na ekranie logowania.
- `Trial`: Numer próby w bieżącej sesji aplikacji (`1`, `2`, ...).
- `Timestamp`: Czas zapisu wiersza podsumowującego (`YYYYMMDD_HHMMSS`).

### Kolumny kinematyczne
- `TotalTime_s`: Łączne okno rejestracji próby w sekundach (`last_time - first_time`).
- `PathLength_units`: Suma odległości euklidesowych między kolejnymi próbkami rysowania.
- `MeanVelocity_units_s`: Średnia prędkość liczona z odległości rysowania podzielonych przez odstępy czasowe.
- `MeanAcceleration_units_s2`: Średnie bezwzględne przyspieszenie wyliczone ze zmian prędkości w czasie.
- `NIV`: Liczba inwersji prędkości; zaimplementowana jako liczba pików profilu prędkości.
- `SurfaceTime_s`: Czas spędzony w stanie rysowania (`pressure > threshold` i poza obszarem przycisku).
- `AirTime_s`: Czas spędzony w stanie hover/bez rysowania (z wyłączeniem interwałów kliknięcia przycisku).

### Kolumny precyzji/błędu
- `RMSE_units`: Błąd średniokwadratowy (Root Mean Square Error) od punktów narysowanych do najbliższych punktów idealnej spirali (odległość nearest-neighbor z `KDTree`).
- `BoundaryCrossings`: Liczba wyjść poza strefę bezpieczną wokół spirali docelowej (przejścia wewnątrz -> na zewnątrz).

### Kolumny segmentacji śladu
- `StrokeCount`: Liczba odrębnych segmentów rysowania (przejścia `0 -> 1` plus pierwsza próbka, jeśli od razu jest stan rysowania).
- `PenLiftCount`: Liczba zdarzeń oderwania rysika (przejścia `1 -> 0`).
- Uwaga: krótkie piki rysowania są odfiltrowywane (debounce), aby ograniczyć przejścia wynikające z szumu.

### Kolumny jakości nacisku
- `MeanPressure`: Średni nacisk rysika dla próbek rysowania.
- `PressureVariability`: Odchylenie standardowe nacisku rysika dla próbek rysowania.
- `HasRealPressure`: `True`, gdy nacisk ma charakter ciągły (a nie tylko binarny, klikopodobny).

### Kolumny próbkowania
- `TotalSamples`: Wszystkie zarejestrowane próbki w próbie.
- `DrawingSamples`: Próbki sklasyfikowane jako rysowanie.
- `HoveringSamples`: Próbki sklasyfikowane jako brak rysowania.

## Schemat surowych danych diagnostycznych (`*_raw.csv`)

Gdy `SAVE_RAW_DATA=True`, każdy wiersz próbki zawiera:
- `time`, `x`, `y`, `x_screen`, `y_screen`
- `pressure`
- `rotation`, `z`, `tangential_pressure`, `button_state`
- `status` (`drawing`, `hovering`, `button_click`)

Pola tilt są celowo wyłączone z surowych rekordów w tej konfiguracji projektu.
