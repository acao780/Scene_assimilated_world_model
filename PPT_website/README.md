# PPT Website

Purpose: this folder contains the interactive presentation website and the PDF slide deck.

## Run the Website

```bash
python run_this_for_web_presentation.py
```

The script installs the Vite dependencies with `npm install` if needed, then starts the local server. Open the printed URL, usually:

```text
http://127.0.0.1:5173/
```

Manual equivalent:

```bash
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

## Contents

- `run_this_for_web_presentation.py`: one-command launcher.
- `index.html`, `src/`, `public/`, `package.json`: Vite website source.
- `rgda_presentation.pdf`: PDF presentation deck.
- `rgda_presentation.tex`: LaTeX source for the deck.

## Website Controls

- Left/right arrows: change slide.
- Space: next slide.
- Qualitative slide dropdown: switch cases.
- `Play all`: starts retrieved, baseline, and scene-assimilated videos together.
- Number keys `1` to `6`: jump between qualitative cases.
