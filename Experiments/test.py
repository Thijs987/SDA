from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
import re

# Initialize the converter
converter = PdfConverter(
    artifact_dict=create_model_dict()
)

# Convert PDF
pdf_path = "../../ProjectData/GPUComputingEra.pdf"
rendered = converter(pdf_path)

# Extract Markdown text
markdown_text = rendered.markdown

# Print extracted content
print(markdown_text)

# Save to Markdown file
with open("output.md", "w", encoding="utf-8") as f:
    f.write(markdown_text)

f = open("output.md", "r+")
l = f.readlines()
c = 0
for i in l:
    l[c] = re.sub(r'\$(?!\$)[\s\S]*?\$', '', i)
    if "|" in i[0]:
        l[c] = ""
    c += 1
f.truncate(0)
f.writelines(l)
f.close()