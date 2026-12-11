"""Imprime el HTML de Reveal.js con Chrome. Ejecutar después de quarto render maml.qmd."""
from pathlib import Path

from playwright.sync_api import sync_playwright


def exportar():
    html = Path(__file__).resolve().with_name("maml.html")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1280, "height": 720}, offline=True)
        page.goto(html.as_uri() + "?print-pdf")
        page.emulate_media(media="print")
        page.wait_for_function("""() => document.querySelectorAll('.pdf-page').length === 13
            && document.body.scrollHeight > 12 * 700""")
        page.evaluate("document.fonts.ready")
        page.evaluate("Promise.all(Array.from(document.images, img => img.decode()))")
        page.evaluate("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
        page.pdf(path=html.with_suffix(".pdf"), prefer_css_page_size=True, print_background=True,
                 display_header_footer=False)
        browser.close()


if __name__ == "__main__":
    exportar()
