
import os
import json
from yaml import safe_load

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ======================================================================
# define : global variables...
#
config_relative_path = "./restAPI_config.yaml"
sample_call_relative_path = "../sample_call/xxxxxx-xxxx.json"

# Get the absolute path of the current file
current_file_path = os.path.dirname(os.path.abspath(__file__))


def summarize(text, config, bart_tokenizer, bart_model):
    prefix = bart_model.config.prefix if bart_model.config.prefix is not None else ""
    return_tensors = config.get("return_tensors", "pt")
    truncation = config.get("truncation", "do_not_truncate")
    padding = config.get("padding", False)

    min_length = config.get("min_length", 30)
    max_length = config.get("max_length", 150)
    do_sample = config.get("do_sample", False)

    skip_special_tokens = config.get("skip_special_tokens", True)
    clean_up_tokenization_spaces = config.get("clean_up_tokenization_spaces", False)
    
    tokens_input = bart_tokenizer(prefix + text, return_tensors=return_tensors, truncation=truncation, padding=padding)
    input_ids = tokens_input['input_ids'].squeeze()
    
    max_input_length = bart_model.config.max_position_embeddings      # position_embedding_type == "absolute"
    # Define sliding window parameters
    stride = int(max_input_length * 0.8)  # 20% overlap

    sub_chunks = [input_ids[i:i+max_input_length] for i in range(0, len(input_ids), stride)]

    summaries = []
    for chunk in sub_chunks:
        # Generate summary
        output_ids = bart_model.generate(chunk.unsqueeze(0), min_length=min_length, max_length=max_length, do_sample=do_sample)
        # Decode summary
        summary = bart_tokenizer.decode(output_ids[0], skip_special_tokens=skip_special_tokens, clean_up_tokenization_spaces=clean_up_tokenization_spaces)
        summaries.append(summary.strip())

    # Combine summaries
    summary = ' '.join(summaries)
    return summary.strip()
    
    
    

if __name__ == "__main__":
    config_path = os.path.join(current_file_path, config_relative_path)
    
    # read config file.
    with open(config_path, "r") as f:
        config = safe_load(f)
        
    bart_config=config["bart"]
    roberta_config=config["roberta"]
    
    print("Initializing BartModel instance")
    # bart_tokenizer = AutoTokenizer.from_pretrained(config.get("model", "summarization"))
    # bart_model = AutoModelForSeq2SeqLM.from_pretrained(config.get("model", "summarization"))
    bart_tokenizer = AutoTokenizer.from_pretrained("sshleifer/distilbart-cnn-12-6")
    bart_model = AutoModelForSeq2SeqLM.from_pretrained("sshleifer/distilbart-cnn-12-6")
    
    # read target json file.
    sample_call_path = os.path.join(current_file_path, sample_call_relative_path)
    
    do_summary_success = False
    with open(sample_call_path, 'r') as file:
        try:
            data = json.load(file)
            # Process the JSON data as needed
            result_segments = data.get('segments')
            
            text = ' '.join([segment['text'] for segment in result_segments])

            print(f"Summarizing result text...", end='')
            summary = summarize(text, bart_config, bart_tokenizer, bart_model)
            print(f"summanry: {summary}")
            data['summanry'] = summary
            do_summary_success = True
                    
        except json.JSONDecodeError as e:
            print("read error json")
            
    if do_summary_success:
        with open(sample_call_path, 'w') as file:
            json.dump(data, file, indent=4)
    
            
    
    





        
        