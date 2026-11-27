import pymupdf

def main():
    # same_page = doc[0]
    # pix = page.get_pixmap()
    # pix.save(f"page-{page.number}.png")
    # areas = page.search_for("oracle")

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
                text = page.get_text("text")
                f.write(text.encode('ascii', 'ignore').decode('ascii'))
                #f.write(text)

if __name__ == "__main__":
    main()