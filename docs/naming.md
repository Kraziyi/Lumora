# Names

An AI picks a tool, an argument or a parameter by its name, often after reading only one line
about it. So one idea has one name everywhere. `tests/test_names.py` checks what a test can.

| what | rule | example |
|---|---|---|
| tool | verb first; the tools of one photo's edit and of a cull start with their object | `stack_astro`, `edit_undo`, `cull_set` |
| AI task | the same words as its `prepare_` tool | `prepare_hdr` and task `hdr` |
| one photo | `input_path` | |
| a group of photos | `files` | |
| output | `output_path` for a file, `output_dir` for a folder | |
| longest side of a picture made for looking | `max_side` | |
| angle | ends in `_deg` | `warm_hue_deg` |
| exposure | ends in `_ev` | `tone.exposure_ev` |
| strength | 0..1, or -1..1 when it goes both ways; no unit in the name | `amount`, `tone.contrast` |
| test file | the module it covers | `core/names.py`, `tests/test_names.py` |

A name identifies; it does not describe. Two or three words are enough, details go into the
description.

## Renaming

Saved edits, scripts and other AIs keep using a published name, so it never stops working:

- a tool: `@tool(..., old_names=("undo_edit",))`
- an argument or an edit parameter: derive the model from `lumora.core.names.Renamed` and list
  the former name in `OLD_NAMES`
- an AI task: `old_names` on the `AITask` class (covers `config.toml` and stored requests)

Former names are accepted everywhere and shown nowhere. Never give one a new meaning.
