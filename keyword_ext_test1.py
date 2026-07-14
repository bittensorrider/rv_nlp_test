
import os
import json

from keybert import KeyBERT
from sentence_transformers import SentenceTransformer

# ======================================================================
# define : global variables...
#
config_relative_path = "./restAPI_config.yaml"
sample_call_relative_path = "../sample_call/xxxxxx-xxxx.json"

# Get the absolute path of the current file
current_file_path = os.path.dirname(os.path.abspath(__file__))


def merge_keywords_candidates(keyword_list):
    # Extract only the strings from the list of tuples
    strings = [item[0] for item in keyword_list]
    # Merge the strings into one string separated by commas
    merged_string = ', '.join(strings)
    return merged_string


def keyword_extract(text, kw_model):
    keywords = kw_model.extract_keywords(text, keyphrase_ngram_range=(2, 2), stop_words='english', use_mmr=True, diversity=0.2)
    string_result = merge_keywords_candidates(keywords)
    
    return string_result
    
    
    

if __name__ == "__main__":
    
    print("Initializing KeyBERT model")
    sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    kw_model = KeyBERT(model=sentence_model)
    
    # read target json file.
    sample_call_path = os.path.join(current_file_path, sample_call_relative_path)
    
    do_keyword_ext_success = False
    with open(sample_call_path, 'r') as file:
        try:
            data = json.load(file)
            # Process the JSON data as needed
            result_segments = data.get('segments')
            
            text = ' '.join([segment['text'] for segment in result_segments])

            print(f"Keyword Extraction...", end='')
            keywords = keyword_extract(text, kw_model)
            print(f"Keyword: {keywords}")
            data['Keyword'] = keywords
            do_keyword_ext_success = True
                    
        except json.JSONDecodeError as e:
            print("read error json")
            
    if do_keyword_ext_success:
        with open(sample_call_path, 'w') as file:
            json.dump(data, file, indent=4)
    
            
