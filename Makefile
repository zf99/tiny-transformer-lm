# Pipeline for the default GPT run. Variables can be overridden on the command line:
#
#   make train eval MODEL=bigram          train and evaluate the bigram model (run name: bigram)
#   make train DEVICE=mps                 train on Apple GPU instead of CPU
#   make train eval STEPS=1000 NAME=quick a shorter run kept under runs/quick/

PYTHON := $(if $(wildcard .venv/bin/python),$(CURDIR)/.venv/bin/python,python3)
MODEL  ?= gpt
NAME   ?= $(MODEL)
DEVICE ?= cpu
STEPS  ?= 5000

.PHONY: all test baselines train eval calibrate leak export

all: test baselines train eval calibrate leak export

test:
	"$(PYTHON)" -m pytest

baselines:
	"$(PYTHON)" -m tinylm.baselines

train:
	"$(PYTHON)" -m tinylm.train --model $(MODEL) --name $(NAME) --device $(DEVICE) --steps $(STEPS)

eval:
	"$(PYTHON)" -m tinylm.evaluate --name $(NAME) --device $(DEVICE)

calibrate:
	"$(PYTHON)" -m tinylm.calibrate --name $(NAME) --device $(DEVICE)

# Leakage demo: the GPT without its causal mask, 500 steps. The evaluation prints the
# validation loss and stores it in runs/leak/metrics.json.
leak:
	"$(PYTHON)" -m tinylm.train --model gpt --no-mask --steps 500 --name leak --device $(DEVICE)
	"$(PYTHON)" -m tinylm.evaluate --name leak --device $(DEVICE)

# Export to TorchScript, then check parity in a fresh process that imports only torch.
export:
	"$(PYTHON)" -m tinylm.export --name $(NAME)
	cd "runs/$(NAME)" && "$(PYTHON)" "$(CURDIR)/scripts/parity_check.py"
