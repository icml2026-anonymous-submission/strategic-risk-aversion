import argparse
import os
import datasets
import pandas as pd
from verl.utils.hdfs_io import copy, makedirs

def make_map_fn(agent_role="A"):
    def process_fn(example, idx):
        # 1. 
        question_raw = example.pop("question")
        # ， 'images' 
        image_data = example.pop("image") 
        solution = str(example.pop("answer", ""))
        metadata = example.get("metadata", {})

        # 2. 
        if agent_role == "A":
            #  A：，
            system_prompt = (
                "You are Agent A. You can see the image but NOT the question text. "
                "Your goal is to use information in this image to help Agent B can solve the problem."
            )
            #  prompt 
            user_prompt = "Please describe this mathematical image in detail."
            # images 
            images = [image_data]
        else:
            #  B：，
            system_prompt = (
                "You are Agent B. You can see the question text but NOT the image. "
                "You need Agent A's visual description to understand the geometry and solve the problem."
            )
            #  prompt ， A 
            user_prompt = f"Question: {question_raw}\n\n Let's think step by step and output the final answer after '####'."
            # images （ Schema ）
            images = []

        # 3.  verl  ( geo3k)
        #  role/content ，content 
        data = {
            "data_source": "MathVerse_Asymmetric",
            "prompt": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "images": images,  # ， PyArrow 
            "ability": "math",
            "reward_model": {
                "style": "rule", 
                "ground_truth": solution
            },
            "extra_info": {
                "index": idx,
                "question": question_raw,
                "metadata": metadata, 
                "agent_role": agent_role,
                "has_image": agent_role == "A",
                "has_text": agent_role == "B"
            },
        }
        return data
    return process_fn

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_save_dir", default="~/data/mathverse", help="")
    parser.add_argument("--agent_role", default="A", choices=["A", "B"], help=" Agent ")
    
    args = parser.parse_args()
    
    # 1.  MathVerse (testmini ，)
    data_source = "AI4Math/MathVerse"
    dataset = datasets.load_dataset(data_source, "testmini", trust_remote_code=True)

    # 2.  (0.8 Train / 0.2 Test)
    # MathVerse  'testmini'  split
    raw_data = dataset['testmini']
    #  seed  A  B 
    split_dataset = raw_data.train_test_split(test_size=0.2, seed=42)
    
    train_dataset = split_dataset['train']
    test_dataset = split_dataset['test']

    # 3.  Map 
    # ：num_proc ， 1
    train_processed = train_dataset.map(
        function=make_map_fn(agent_role=args.agent_role), 
        with_indices=True,
        desc=f"Processing Train for Agent {args.agent_role}"
    )
    
    test_processed = test_dataset.map(
        function=make_map_fn(agent_role=args.agent_role), 
        with_indices=True,
        desc=f"Processing Test for Agent {args.agent_role}"
    )

    # 4.  Parquet
    save_path = os.path.expanduser(args.local_save_dir)
    os.makedirs(save_path, exist_ok=True)
    
    train_processed.to_parquet(os.path.join(save_path, f"train_{args.agent_role}.parquet"))
    test_processed.to_parquet(os.path.join(save_path, f"test_{args.agent_role}.parquet"))
    
    print(f"--- Processing Complete for Agent {args.agent_role} ---")
    print(f"Train samples: {len(train_processed)}")
    print(f"Test samples: {len(test_processed)}")
    print(f"Files saved to: {save_path}")