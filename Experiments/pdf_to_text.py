from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
import re

def main():
    # Initialize the converter
    converter = PdfConverter(artifact_dict=create_model_dict())

    # Read all the paths
    f = open("pdf_paths.txt")
    paths = f.read()
    paths = paths.split("\n")
    f.close()

    with open("text_only.txt", "w") as f:
        # Read all the text in the pdfs
        for i in range(len(paths)):
            rendered = converter(paths[i])
            markdown_text = rendered.markdown
            f.write(markdown_text)

    f = open("text_only.txt", "r+")
    l = f.readlines()

    c = 0
    for i in l:
        temp = re.sub(r'\$(?!\$)[\s\S]*?\$', '', i)
        temp = re.sub(r'^\.\.{2,}', '', temp)
        temp = re.sub(r'^#+\s*', '', temp)
        if "|" == temp[0]:
            temp = ""
        l[c] = temp
        c += 1
    f.truncate(0)
    f.writelines(l)
    f.close()


if __name__ == "__main__":
    main()