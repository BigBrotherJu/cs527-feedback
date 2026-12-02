# AGENTS.md

Guidance for coding agents working in this repository. See README.md for what the experiment is and how to run it; it builds on ../cs527_project, which has its own AGENTS.md.

## File formatting

- **Line length.** Write code files with lines of at most 80 characters: Python, shell, Dockerfiles and TOML. When a line would be longer, wrap it by grouping arguments, splitting a string into adjacent literals, or naming an intermediate value. A string split this way must stay identical, which matters most for text the agent or the model reads (prompts, tool descriptions).
- **Final newline.** End every non-empty file with exactly one newline: no missing newline at the end, and no blank line after the last line. Empty files, such as `__init__.py`, stay empty.

Exceptions to the line length:

- Markdown files (README.md, this file) put each paragraph on one line.
- Data files (`shapes.json`, `hidden_shapes.json`) keep one shape per line.
- Upstream diffs (`ref.patch`) are kept as they are.
- The config overlay (`feedback/config.yaml`) keeps its templates' exact content, even where a line is longer.
- The tools' prompt lines (`docs` in `tools_prompt`, `feedback/arms.py`) are written as they appear in the prompt, one source line per prompt line, even where a line is longer.

To check:

```bash
git ls-files '*.py' '*.sh' '*.toml' '*Dockerfile' | xargs awk 'length > 80 {print FILENAME ":" FNR}'
git ls-files | while read f; do [ -s "$f" ] && { [ "$(tail -c1 "$f" | xxd -p)" = 0a ] && [ "$(tail -c2 "$f" | xxd -p)" != 0a0a ] || echo "$f"; }; done
```

## No hardcoding

Define every name, path or setting in one place and refer to it everywhere else. Values cs527_project defines (task settings, image names, container paths) are imported from it, never repeated here; this experiment's own values belong in a constant in the module that owns them (`feedback/arms.py` for the arms and their tools). Other code, comments and docstrings use that constant or field instead of repeating its value, so changing it takes one edit.
