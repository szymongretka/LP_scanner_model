# Kontrakt modelu TFLite — detektor tablic (`model.tflite`)

Spec dla projektu treningowego (Python). Android czyta model surowym `Interpreter`
(nie MediaPipe) i letterboxuje wejście sam. Trening MUSI odwzorować ten preprocessing
1:1, inaczej wraca rozjazd train/serve.

> ⚠️ **ZMIANA ŁAMIĄCA (256 → 512).** Rozdzielczość wejścia podniesiona z 256×256
> na **512×512**, żeby małe/odległe tablice miały dość pikseli do detekcji (to był
> główny powód słabej detekcji przy jeździe). **Android MUSI zmienić rozmiar
> docelowy letterboxa na 512** — matematyka jest identyczna, zmienia się tylko
> stała 256 → 512. Stary i nowy model nie są wymienne.

## Wejście
| Pole | Wartość |
|---|---|
| Kształt | `float32 [1, 512, 512, 3]` |
| Kanały | **RGB** (nie BGR) |
| Normalizacja | `px/127.5 - 1` → `[-1, 1]` (mean=127.5, std=127.5) |
| Preprocessing | **LETTERBOX** (zachowanie proporcji + padding), NIE stretch |
| Kolor paddingu | szary **(114, 114, 114)** |

Letterbox (i jego odwrócenie po stronie Androida):
```
scale  = 512 / max(h, w)
newW   = round(w * scale);  newH = round(h * scale)
padX   = (512 - newW) / 2;  padY = (512 - newH) / 2
# odwrócenie boxa do pikseli oryginału:
x_orig = (x_norm * 512 - padX) / scale
y_orig = (y_norm * 512 - padY) / scale
```

## Wyjście (SSD — 4 tensory, kolejność sztywna)
| Idx | Nazwa | Kształt | Uwaga |
|---|---|---|---|
| 0 | boxes | `[1, 10, 4]` | **`[ymin, xmin, ymax, xmax]`** znorm. [0,1] — **Y przed X!** |
| 1 | classes | `[1, 10]` | zawsze 0 (jednoklasowy `license_plate`) |
| 2 | scores | `[1, 10]` | |
| 3 | num_detections | `[1]` | iterować po tylu boxach (do 10) |

- **N = 10**, multi-detekcja (do 10 tablic naraz).
- **NMS wbudowany w model** — Android nie deduplikuje.
- **Tylko builtin opy, BEZ Flex delegate** — eksport z Flex wysypie aplikację
  (model jest mmapowany; `aaptOptions { noCompress "tflite" }`).

## Twarde założenia skalibrowane do modelu (NIE łamać po cichu)
- **Próg score = 0.8** zaszyty na sztywno w Androidzie. (Rozdział ≥0.89 / ≤0.75
  pochodzi sprzed zmiany na 512 — **do przeliczenia po retreningu**.) **Po każdym
  retreningu rozkład score się zmienia — trzeba przestroić próg w kodzie.** Uruchom
  `python inspect_model.py` (proponuje próg w najszerszej luce rozkładu) i podaj
  docelowy próg do ustawienia w Androidzie.
- **Margines pokrycia (TARGET_BOX_MARGIN = 0.05) WBUDOWANY w model.** Android nie
  dodaje własnego — nie dubluj marginesu.
- Eksport deterministyczny (stały seed).

## Realne warunki wejścia w produkcji (istotne dla danych treningowych)
- Źródło klatki: **1280×720 (HD) lub 1920×1080 (Full HD), zawsze 16:9**, potem
  downscale do **512×512** (było 256). Podniesienie do 512 daje małej/odległej
  tablicy ~2× więcej pikseli — po to ta zmiana. Dane treningowe powinny obficie
  zawierać małe/odległe tablice w kadrze 16:9 po letterboxie do 512.
- Tablice mniejsze niż ~12 px szerokości / ~4 px wysokości (w wejściu 512) są
  ignorowane w treningu (za mało pikseli, żeby je zlokalizować/odczytać) — nie
  oczekuj ich detekcji.
- Klatka jest obracana „do góry" przed inferencją (tablice w normalnej orientacji).

## Checklist po re-eksporcie
1. Zachowaj I/O: **wejście 512×512**, RGB, [-1,1], letterbox 114, wyjście
   `[ymin,xmin,ymax,xmax]`, N=10, NMS wbudowany, bez Flex.
2. Zaktualizuj rozmiar letterboxa po stronie Androida na 512.
3. Zweryfikuj rozkład score (`python inspect_model.py`) → podaj nowy próg zamiast 0.8.
4. Podmień `app/src/main/assets/model.tflite`.
5. Weryfikacja boxów wymaga fizycznego telefonu z kamerą.