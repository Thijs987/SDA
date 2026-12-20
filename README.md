# SDA
The PDFs we've used can be found in the folder ProjectData.

The code to read the PDFs can be found in the folderPdfTexts. This code reads the PDFs and deletes the parts before the abstract and from references to the next abstract. It also mostly cleans up the PDFs from unwanted data (e.g. dots repeating more than 3 times. It takes the PDFs specified in pdf_paths.txt and puts the text in text_only.txt. This is done by running ```python3 pdf_to_text.py``` from the folder PdfTexts.
The text from PdfTexts/text_only.txt should be manually copied to data/text_only.txt, to prevent accidentally changing the data.

The code for the experiments for the subquestions can be found in the folder Experiments. These programs use the text from data/text_only.txt. Running one of these programs is done by running the wanted program (sq1_similarity.py, sq2_length.py, sq3_originality.py, or sq4_cross_entropy.py) from the root folder (so the SDA folder), by using ```python3 Experiments/<program name>```.
The programs are for the subquestion number specified in its name after sq (so for subquestion 1, run sq1, etc.).

The model can be found in the root folder at model.py. The experiment scripts import this model and train it using the data from ```data/text_only.txt```. There is no need to train the model seperately before running an experiment. However, if you want to, the model can be ran from the root (the SDA folder), by using ```python3 model.py <input text>```. Additionally, you can add the flags ```--n``` for ngrams and ```--length``` for the length of the text. Normally, they are 3 for n and 1000 for length.
