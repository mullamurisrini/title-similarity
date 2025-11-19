import numpy as np
from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

import warnings
warnings.filterwarnings('ignore')

from fuzzywuzzy import fuzz
from fuzzywuzzy import process
import sqlite3

app = Flask(__name__)

def get_all_titles():
    conn = sqlite3.connect('titles.db')
    c = conn.cursor()
    c.execute("SELECT Titles FROM title")
    titles = [row[0] for row in c.fetchall()]
    conn.close()
    return titles

def check_similarity(new_title, titles):
    similarities = {}
    for title in titles:
        similarity = fuzz.ratio(new_title, title)
        similarities[title] = similarity
    return similarities

titles = get_all_titles()

@app.route('/')
@app.route('/home')
def home():
	return render_template('home.html')


@app.route('/predict',methods=['POST'])
def predict():
    
    prompt = request.form['text']
    similarities = check_similarity(prompt, titles)
    most_similar_title = max(similarities, key=similarities.get)
    similarity_score = similarities[most_similar_title]
    
    # Simple similarity ratio
    similarity_ratio = fuzz.ratio(prompt, titles)
    #print(f"Similarity Ratio: {similarity_ratio}%")

    # Partial ratio (useful if you want to compare parts of strings)
    partial_ratio = fuzz.partial_ratio(prompt, titles)
    #print(f"Partial Similarity Ratio: {partial_ratio}%")

    # Token sort ratio (ignores word order)
    token_sort_ratio = fuzz.token_sort_ratio(prompt, titles)
    #print(f"Token Sort Similarity Ratio: {token_sort_ratio}%")

    # Token set ratio (ignores duplicate words and word order)
    token_set_ratio = fuzz.token_set_ratio(prompt, titles)
    #print(f"Token Set Similarity Ratio: {token_set_ratio}%")

    return render_template('prediction.html', output=most_similar_title, score = similarity_score, partial = partial_ratio, tokenset = token_set_ratio)




if __name__ == "__main__":
    app.run(debug=False)
