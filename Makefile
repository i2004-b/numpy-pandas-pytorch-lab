.PHONY: install test test-exercises test-numpy test-pandas test-pytorch lint clean

PYTHON ?= python3

install:
	$(PYTHON) -m pip install -r requirements.txt

# Verifies the included answer keys. Use test-exercises while solving TODOs.
test:
	LAB_TEST_TARGET=solutions $(PYTHON) -m pytest

test-exercises:
	LAB_TEST_TARGET=exercises $(PYTHON) -m pytest

test-numpy:
	LAB_TEST_TARGET=solutions $(PYTHON) -m pytest lessons/01_numpy_basics lessons/02_numpy_intermediate lessons/03_numpy_advanced mini_projects/01_numpy_image_filters

test-pandas:
	LAB_TEST_TARGET=solutions $(PYTHON) -m pytest lessons/04_pandas_basics lessons/05_pandas_intermediate lessons/06_pandas_advanced mini_projects/02_pandas_data_cleaning_pipeline

test-pytorch:
	LAB_TEST_TARGET=solutions $(PYTHON) -m pytest lessons/10_pytorch_tensors lessons/11_pytorch_datasets_dataloaders lessons/13_pytorch_autograd lessons/14_pytorch_building_models lessons/15_pytorch_training_loop mini_projects/05_pytorch_mlp_classifier mini_projects/06_pytorch_custom_dataset_project mini_projects/07_pandas_to_pytorch_pipeline

lint:
	$(PYTHON) -m compileall lessons mini_projects capstone tests

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -prune -exec rm -rf {} +

