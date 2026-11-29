"""Exporta trabalhos/trabalho-02/MODEL_CARD.md para HTML e PDF.

Requer o pacote `markdown` e Microsoft Edge ou Google Chrome (impressão headless).
Execute a partir da raiz: `python scripts/gerar_model_card.py`.
"""
import shutil
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
T2 = ROOT / 'trabalhos' / 'trabalho-02'
SOURCE = T2 / 'MODEL_CARD.md'
HTML = T2 / 'MODEL_CARD.html'
PDF = T2 / 'T2_Model_Card.pdf'
BROWSERS = [
    r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
    r'C:\Program Files\Google\Chrome\Application\chrome.exe',
    'msedge', 'google-chrome', 'chromium',
]

CSS = """
@page { size: A4; margin: 16mm 15mm; }
body { font-family: Calibri, 'Segoe UI', Arial, sans-serif; font-size: 10.5pt;
       line-height: 1.38; color: #111; }
h1 { font-size: 17pt; text-align: center; margin: 0 0 10px; }
h2 { font-size: 13pt; border-bottom: 1px solid #999; padding-bottom: 2px; margin-top: 18px;
     break-after: avoid; }
h3 { font-size: 11.5pt; margin-top: 14px; break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 10px; font-size: 9pt;
        break-inside: avoid; }
th, td { border: 1px solid #555; padding: 3px 5px; vertical-align: top; }
th { background: #eee; }
img { display: block; max-width: 100%; margin: 6px auto; break-inside: avoid; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f3f3f3; padding: 0 2px; }
hr { border: 0; border-top: 1px solid #333; margin: 12px 0; }
ul { margin: 4px 0 8px; padding-left: 20px; }
p { margin: 4px 0 8px; text-align: justify; }
"""


def main() -> None:
    body = markdown.markdown(SOURCE.read_text(encoding='utf-8'), extensions=['tables'])
    HTML.write_text(
        f'<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
        f'<title>Model Card — T2</title><style>{CSS}</style></head><body>{body}</body></html>',
        encoding='utf-8',
    )
    browser = next((b for b in BROWSERS if Path(b).is_file() or shutil.which(b)), None)
    if browser is None:
        raise SystemExit(f'HTML gerado em {HTML}; nenhum navegador encontrado para o PDF.')
    subprocess.run(
        [browser, '--headless', '--disable-gpu', '--no-pdf-header-footer',
         f'--print-to-pdf={PDF}', HTML.as_uri()],
        check=True, capture_output=True, timeout=120,
    )
    print(f'PDF gerado: {PDF}')


if __name__ == '__main__':
    main()
