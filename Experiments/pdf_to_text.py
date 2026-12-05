import pymupdf
import re

def main():
    # Read all the paths
    f = open("pdf_paths.txt")
    paths = f.read()
    paths = paths.split("\n")
    f.close()

    with open("text_only.txt", "w") as f:
        # Read all the text in the pdfs
        for i in range(len(paths)):
            doc = pymupdf.open(paths[i])
            for j in range(doc.page_count):
                page = doc.load_page(j)
                rect = page.rect
                height = 60
                clip = pymupdf.Rect(0, height, rect.width, rect.height-height)
                text = page.get_text(clip=clip)
                # Write new text to text_only.txt
                f.write(text.encode('ascii', 'ignore').decode('ascii'))

    f = open("text_only.txt", "r+")
    l = f.readlines()

    c = 0
    for i in l:
        l[c] = re.sub(r'^\.\.{2,}', '', i)
        c += 1
    f.seek(0)
    f.truncate(0)
    f.writelines(l)
    f.close()


if __name__ == "__main__":
    main()
