
import os
import json
import numpy as np
from yaml import safe_load
from scipy.special import softmax

from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ======================================================================
# define : global variables...
#
config_relative_path = "./restAPI_config.yaml"
sample_call_relative_path = "../sample_call/xxxxxx-xxxx.json"

# Get the absolute path of the current file
current_file_path = os.path.dirname(os.path.abspath(__file__))


def sentiment_analyze(text, roberta_config, roberta_tokenizer, roberta_model, roberta_labels):
    
    return_tensors = roberta_config.get("return_tensors", "pt")

    encoded_input = roberta_tokenizer(text, return_tensors=return_tensors)
    input_ids = encoded_input['input_ids'].squeeze()

    max_input_length = roberta_model.config.max_position_embeddings      # position_embedding_type == "absolute"
    if roberta_model.config.position_embedding_type == "absolute":
        max_input_length -= 2
    # Define sliding window parameters
    stride = int(max_input_length * 0.8)  # 20% overlap

    sub_chunks = [input_ids[i:i+max_input_length] for i in range(0, len(input_ids), stride)]

    predictions = []
    for chunk in sub_chunks:
        output = roberta_model(chunk.unsqueeze(0)).logits
        scores = output[0].detach().numpy()
        predictions.append(scores)

    stacked_predictions = np.stack(predictions)
    # Compute the mean across the stacked arrays
    scores = np.mean(stacked_predictions, axis=0)
    scores = softmax(scores)

    ranking = np.argsort(scores)[::-1]

    sentiment = {roberta_labels[ranking[i]]: np.round(float(scores[ranking[i]]), 3) for i in range(scores.shape[0])}
    best_sentiment = max(sentiment.items(), key=lambda x: x[1])[0]

    return best_sentiment
    
    
    

if __name__ == "__main__":
    config_path = os.path.join(current_file_path, config_relative_path)
    
    # read config file.
    with open(config_path, "r") as f:
        config = safe_load(f)
        
    roberta_config=config["roberta"]
    
    print("Initializing RobertaModel instance")
    roberta_tokenizer = AutoTokenizer.from_pretrained("SamLowe/roberta-base-go_emotions")
    roberta_model = AutoModelForSequenceClassification.from_pretrained("SamLowe/roberta-base-go_emotions")
    roberta_labels = roberta_model.config.id2label
    
    
    
    # read target json file.
    sample_call_path = os.path.join(current_file_path, sample_call_relative_path)
    
    do_sentiment_success = False
    with open(sample_call_path, 'r') as file:
        try:
            data = json.load(file)
            # Process the JSON data as needed
            result_segments = data.get('segments')
            
            text = ' '.join([segment['text'] for segment in result_segments])

            print(f"Sentiment Analyze result text...", end='')
            sentiment = sentiment_analyze(text, roberta_config, roberta_tokenizer, roberta_model, roberta_labels)
            print(f"sentiment: {sentiment}")
            data['sentiment'] = sentiment
            do_sentiment_success = True
                    
        except json.JSONDecodeError as e:
            print("read error json")
            
    if do_sentiment_success:
        with open(sample_call_path, 'w') as file:
            json.dump(data, file, indent=4)
    
            
    
    





        
        