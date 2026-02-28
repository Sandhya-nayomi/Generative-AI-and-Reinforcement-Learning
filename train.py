import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, PeftModel

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)


# Load dataset
dataset = load_dataset("squad")

# Use manageable subsets
train_dataset = dataset["train"].select(range(30000))
val_dataset = dataset["validation"].select(range(500))

# Model and tokenizer
model_name = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Preprocessing
def preprocess(example):
    input_text = "question: " + example["question"] + " context: " + example["context"]
    target_text = example["answers"]["text"][0]

    model_inputs = tokenizer(
        input_text,
        max_length=384,
        truncation=True,
    )

    labels = tokenizer(
        text_target=target_text,
        max_length=32,
        truncation=True,
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

train_data = train_dataset.map(
    preprocess,
    remove_columns=train_dataset.column_names,
    load_from_cache_file=False,
)

val_data = val_dataset.map(
    preprocess,
    remove_columns=val_dataset.column_names,
    load_from_cache_file=False,
)

data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer)

# Evaluation function
def normalize(text):
    return text.lower().strip()

def evaluate_model(model, dataset, num_samples=500):
    model.eval()
    correct = 0
    total = 0

    for sample in dataset.select(range(num_samples)):
        input_text = "question: " + sample["question"] + " context: " + sample["context"]
        real_answer = normalize(sample["answers"]["text"][0])

        inputs = tokenizer(input_text, return_tensors="pt").to(device)
        outputs = model.generate(**inputs, max_new_tokens=32)

        prediction = tokenizer.decode(outputs[0], skip_special_tokens=True)
        prediction = normalize(prediction)

        if prediction == real_answer:
            correct += 1

        total += 1

    return correct / total * 100

# EXPERIMENT 1 — BASELINE
print("\nRunning baseline evaluation...")
baseline_model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
baseline_acc = evaluate_model(baseline_model, val_dataset)
print(f"Baseline Exact Match: {baseline_acc:.2f}%")


# EXPERIMENT 2 — FULL FINE-TUNING
print("\nStarting full fine-tuning...")

full_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

training_args_full = Seq2SeqTrainingArguments(
    output_dir="./full_ft",
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=3,
    learning_rate=1e-4,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_steps=100,
    report_to="none",
)

trainer_full = Seq2SeqTrainer(
    model=full_model,
    args=training_args_full,
    train_dataset=train_data,
    eval_dataset=val_data,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

trainer_full.train()
trainer_full.save_model("./full_ft_model")

full_model.to(device)
full_acc = evaluate_model(full_model, val_dataset)
print(f"Full Fine-Tuning Exact Match: {full_acc:.2f}%")


# EXPERIMENT 3 — LoRA FINE-TUNING
print("\nStarting LoRA fine-tuning...")

lora_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q", "v"],
    lora_dropout=0.05,
    bias="none",
    task_type="SEQ_2_SEQ_LM",
)

lora_model = get_peft_model(lora_model, lora_config)

training_args_lora = Seq2SeqTrainingArguments(
    output_dir="./lora_ft",
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=3,
    learning_rate=1e-4,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_steps=100,
    report_to="none",
)

trainer_lora = Seq2SeqTrainer(
    model=lora_model,
    args=training_args_lora,
    train_dataset=train_data,
    eval_dataset=val_data,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

trainer_lora.train()
trainer_lora.save_model("./lora_model")

lora_model.to(device)
lora_acc = evaluate_model(lora_model, val_dataset)
print(f"LoRA Fine-Tuning Exact Match: {lora_acc:.2f}%")


# FINAL COMPARISON
print("\nFinal Comparison:")
print(f"Baseline: {baseline_acc:.2f}%")
print(f"Full Fine-Tuning: {full_acc:.2f}%")
print(f"LoRA Fine-Tuning: {lora_acc:.2f}%")
