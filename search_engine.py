#-------------------------------------------------------------
# AUTHOR: Seanglong Lim
# FILENAME: search_engine.py
# SPECIFICATION: description of the program
# FOR: CS 5180- Assignment #1
# TIME SPENT: 5 hours
#-----------------------------------------------------------*/

# ---------------------------------------------------------
#Importing some Python libraries
# ---------------------------------------------------------
import csv
from sklearn.feature_extraction.text import CountVectorizer
from nltk.stem import PorterStemmer
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')

documents = []

# ---------------------------------------------------------
# Reading the data in a csv file
# ---------------------------------------------------------
with open('collection.csv', 'r') as csvfile:
  reader = csv.reader(csvfile)
  for i, row in enumerate(reader):
         if i > 0:  # skipping the header
            documents.append (row[0])

# ---------------------------------------------------------
# Print original documents
# ---------------------------------------------------------
# --> add your Python code here

for d in documents:
    print(d)

# ---------------------------------------------------------
# Instantiate CountVectorizer informing 'word' as the analyzer, Porter stemmer as the tokenizer, stop_words as the identified stop words,
# unigrams and bigrams as the ngram_range, and binary representation as the weighting scheme
# ---------------------------------------------------------
# --> add your Python code here

from nltk import word_tokenize


ps = PorterStemmer()

def tokenization(text):
    text = text.replace(".","")
    return [ps.stem(t) for t in word_tokenize(text.lower())]

vectorizer = CountVectorizer(
    analyzer =  'word',
    tokenizer = tokenization,
    stop_words = 'english',
    ngram_range = (1,2),
    binary = True
)

# ---------------------------------------------------------
# Fit the vectorizer to the documents and encode the them
# ---------------------------------------------------------
# --> add your Python code here

vectorizer.fit(documents)
document_matrix = vectorizer.transform(documents)

# ---------------------------------------------------------
# Inspect vocabulary
# ---------------------------------------------------------
print("Vocabulary:", vectorizer.get_feature_names_out().tolist())

# ---------------------------------------------------------
# Fit the vectorizer to the query and encode it
# ---------------------------------------------------------
# --> add your Python code here

query = "I love dogs"
query_vector = vectorizer.transform([query])

# ---------------------------------------------------------
# Convert matrices to plain Python lists
# ---------------------------------------------------------
# --> add your Python code here

doc_vectors = document_matrix.toarray().tolist()
query_vector = query_vector.toarray()[0].tolist()

# ---------------------------------------------------------
# Compute dot product
# ---------------------------------------------------------

scores = []
# --> add your Python code here
for doc_vec in doc_vectors:
  scores.append(sum(q * d for q, d in zip(query_vector, doc_vec)))

# ---------------------------------------------------------
# Sort documents by score (descending)
# ---------------------------------------------------------

ranking = []
# --> add your Python code here
ranking = sorted(
  list(enumerate(scores, start=1)),
  key=lambda x: x[1],
  reverse=True
)

print("Scores:", scores)
print("Ranking:", ranking)