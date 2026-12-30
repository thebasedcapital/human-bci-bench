.PHONY: all build-data task1-suite task2-suite rust-verify blind-agents clean-cache

all: build-data task2-suite task1-suite

build-data:
	uv run python tasks/01-human-brain-to-text/environment/build_data.py
	uv run python tasks/02-causal-human-prosthetic/environment/build_data.py

task1-suite:
	uv run python tasks/01-human-brain-to-text/run_baselines_and_ablations.py

task2-suite:
	uv run python tasks/02-causal-human-prosthetic/run_baselines_and_ablations.py

rust-verify:
	uv run python tasks/02-causal-human-prosthetic/compile_rust_stream.py

blind-agents:
	uv run python run_blind_agent.py --task 02-causal-human-prosthetic --model antigravity/claude-opus-5-5-high --max-steps 22
	uv run python run_blind_agent.py --task 02-causal-human-prosthetic --model antigravity/claude-sonnet-5-5-high --max-steps 22
	uv run python run_blind_agent.py --task 01-human-brain-to-text --model antigravity/claude-opus-5-5-high --max-steps 24
