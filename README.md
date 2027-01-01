# Redline

Redline is a fast, open-source writing assistant that runs locally on a standard CPU. It checks grammar, spelling, punctuation, clarity, conciseness, delivery, and tone while keeping your writing voice intact.

## What Redline Does

- **Always-on grammar, spelling, and punctuation:** Catches agreement errors, verb tense and form mistakes, missing articles, typos, comma splices, and missing commas in every mode.
- **Four writing modes:**
  - **Standard:** Polishes flow, replaces weak phrases with stronger words, removes repeated word echoes, and flags hedging language.
  - **Academic:** Shifts casual phrasing and contractions into formal, precise prose.
  - **Concise:** Cuts wordy idioms, redundancies, and filler clauses while keeping every fact.
  - **Casual:** Simplifies stiff or bureaucratic phrasing into plain, natural English.
- **Live web writing desk:** Shows color-coded inline underlines as you type, live Grammar & style and Clarity & flow status, individual accept/ignore suggestions, alternative word choices, a tone indicator, a writing quality bar, and session-persistent ignore.
- **CPU-native and private:** Uses compact INT8 ONNX and CTranslate2 models trained on human-edited text. No GPU and no third-party API keys are required.

## Quick Start

```bash
git clone https://github.com/metacogneuron/redline.git
cd redline
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader wordnet omw-1.4
```

Start the server (downloads the compact INT8 models from Hugging Face on first run):

```bash
REDLINE_AUTO_DOWNLOAD=1 uvicorn app.server_suite:app --host 127.0.0.1 --port 8130
```

On Windows PowerShell:

```powershell
$env:REDLINE_AUTO_DOWNLOAD="1"
uvicorn app.server_suite:app --host 127.0.0.1 --port 8130
```

Open http://127.0.0.1:8130 in your browser.

## Models

Pretrained INT8 models live on Hugging Face at https://huggingface.co/lazymonster/redline-suite.

## Integrations

- **Browser extension (Chrome, Edge, Brave):** Load `integrations/browser-extension` as an unpacked extension in developer mode. Uses a Manifest V3 background service worker and Shadow DOM overlay so it works on HTTPS sites without losing rich-text formatting. See [integrations/browser-extension/README.md](integrations/browser-extension/README.md).
- **Microsoft Word:** Sideload `integrations/word-addin/manifest.xml` (served automatically by Redline at `/word/taskpane.html`) to check selections or full documents with occurrence-accurate edits. See [integrations/word-addin/README.md](integrations/word-addin/README.md).
- **LibreOffice Writer:** Install `integrations/libreoffice/RedlineWriter.oxt` via **Tools -> Extension Manager -> Add** to add a **Redline** menu and interactive review panel with formatting-preserving edits. See [integrations/libreoffice/README.md](integrations/libreoffice/README.md).

## API Endpoints

- `GET /api/health` returns loaded engine status.
- `POST /api/check` accepts `{"text": "...", "mode": "standard|academic|concise|casual"}` and returns inline span suggestions, tone score, writing quality score, and flagged rewrite spans.
- `POST /api/rewrite` accepts `{"text": "...", "mode": "standard|academic|concise|casual|fuse|split"}` and returns a guarded rewrite.

## Documentation

- [Project Guide & Code Architecture](docs/00-project-guide.md)
- [Linguistic & Editorial Foundations](docs/07-linguistic-and-editorial-foundations.md)

## Support

Redline is free and open source. If you find it useful, you can support the project at https://selar.com/showlove/metacogneuron.

## License

Code is released under the Apache-2.0 license.
