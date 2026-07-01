"""Render the local research note without network access."""
from pathlib import Path
import markdown
from weasyprint import HTML

paper = Path("paper")
doc = markdown.markdown((paper/"paper.md").read_text(), extensions=["tables", "fenced_code"])
html = paper/"paper.html"
html.write_text('<!doctype html><html lang="en"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                '<meta name="author" content="Vaibhav Kapoor">'
                '<title>Verdict | Can GPT-2 tell when it is wrong?</title>'
                '<link rel="stylesheet" href="style.css"><body>'+doc+'</body></html>')
HTML(filename=str(html)).write_pdf(paper/"paper.pdf")
