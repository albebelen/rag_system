import yaml

def load_dataset(file_name):
    with open(file_name, "r", encoding="utf-8") as file:
        yaml_data = yaml.safe_load(file)

    # Create the clean dictionary your code already knows how to use
    dataset = {
        "question": [],
        "ground_truth": [],
        "contexts": [], # We leave this empty for now! 
        "reference": []
    }

    # Extract only what Ragas needs
    for item in yaml_data:
        dataset["question"].append(item["question"])
        # Note: Ragas specifically looks for the key 'ground_truth', not 'answer'
        dataset["ground_truth"].append(item["ground_truth"])
        # refs = item.get("article_refs", "")
        # if isinstance(refs, list):
        #     refs_str = ", ".join(str(r) for r in refs)
        # else:
        #     refs_str = str(refs)
        # dataset["reference"].append(refs_str)
        dataset["reference"].append(item["ground_truth"])

    return dataset


