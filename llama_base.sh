python inference.py --model_name llama3.1-8b --test_dataset_name MMLU --method_name dylan
python inference.py --model_name llama3.1-8b --test_dataset_name MMLU --method_name llm_debate
python inference.py --model_name llama3.1-8b --test_dataset_name MMLU --method_name macnet

python inference.py --model_name llama3.1-8b --test_dataset_name SciBench --method_name dylan
python inference.py --model_name llama3.1-8b --test_dataset_name SciBench --method_name llm_debate
python inference.py --model_name llama3.1-8b --test_dataset_name SciBench --method_name macnet

python inference.py --model_name llama3.1-8b --test_dataset_name GPQA --method_name dylan
python inference.py --model_name llama3.1-8b --test_dataset_name GPQA --method_name llm_debate
python inference.py --model_name llama3.1-8b --test_dataset_name GPQA --method_name macnet

python inference.py --model_name llama3.1-8b --test_dataset_name MMLU --method_name autogen
python inference.py --model_name llama3.1-8b --test_dataset_name GPQA --method_name autogen
python inference.py --model_name llama3.1-8b --test_dataset_name SciBench --method_name autogen
python inference.py --model_name llama3.1-8b --test_dataset_name MMLU --method_name self_consistency
python inference.py --model_name llama3.1-8b --test_dataset_name GPQA --method_name self_consistency
python inference.py --model_name llama3.1-8b --test_dataset_name SciBench --method_name self_consistency

python inference.py --model_name llama3.1-8b --test_dataset_name AIME-2024 --method_name dylan
python inference.py --model_name llama3.1-8b --test_dataset_name AIME-2024 --method_name macnet
python inference.py --model_name llama3.1-8b --test_dataset_name AIME-2024 --method_name autogen
python inference.py --model_name llama3.1-8b --test_dataset_name AIME-2024 --method_name self_consistency
python inference.py --model_name llama3.1-8b --test_dataset_name AQUA-RAT --method_name dylan
python inference.py --model_name llama3.1-8b --test_dataset_name AQUA-RAT --method_name macnet
python inference.py --model_name llama3.1-8b --test_dataset_name AQUA-RAT --method_name autogen
python inference.py --model_name llama3.1-8b --test_dataset_name AQUA-RAT --method_name self_consistency
python inference.py --model_name llama3.1-8b --test_dataset_name GSM8K --method_name dylan
python inference.py --model_name llama3.1-8b --test_dataset_name GSM8K --method_name macnet
python inference.py --model_name llama3.1-8b --test_dataset_name GSM8K --method_name autogen
python inference.py --model_name llama3.1-8b --test_dataset_name GSM8K --method_name self_consistency

python inference.py --model_name llama3.1-8b --test_dataset_name MedQA --method_name dylan
python inference.py --model_name llama3.1-8b --test_dataset_name MedQA --method_name macnet
python inference.py --model_name llama3.1-8b --test_dataset_name MedQA --method_name autogen
python inference.py --model_name llama3.1-8b --test_dataset_name MedQA --method_name self_consistency
python inference.py --model_name llama3.1-8b --test_dataset_name MedMCQA --method_name dylan
python inference.py --model_name llama3.1-8b --test_dataset_name MedMCQA --method_name macnet
python inference.py --model_name llama3.1-8b --test_dataset_name MedMCQA --method_name autogen
python inference.py --model_name llama3.1-8b --test_dataset_name MedMCQA --method_name self_consistency


